"""MGA-UNet ISIC2018 R2Q1: outer 5-fold + inner validation + automatic outer HD95.

Replace the project-root train.py with this file (rename it to train.py).

Training (default):
  python train.py
Train folds 2..4 in an existing or new output folder:
  python train.py --start-fold 2 --end-fold 5 --results-dir "D:\\...\\results\\run_name"
Calculate outer-fold metrics + HD95 from existing best weights WITHOUT retraining:
  python train.py --eval-only --results-dir "D:\\...\\results\\run_name"

Outer test is never used for checkpoint or hyperparameter selection.
HD95: 8-connected binary-mask surface, Euclidean pixel units, pooled symmetric
nearest-surface distances (95th percentile). Both empty => 0 px;
exactly one empty => image diagonal px (predeclared finite penalty).
The HD95 convention should be made consistent with manuscript/baseline metrics.
"""
# Diagnostics: set thread environment before loading numpy/torch/scipy.
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("PYTHONFAULTHANDLER", "1")
# Set MGA_DEBUG_SYNC=0 to disable costly per-stage GPU synchronization.
os.environ.setdefault("MGA_DEBUG_SYNC", "1")
import faulthandler
faulthandler.enable(all_threads=True)

import argparse
import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from scipy.spatial import cKDTree  # Does NOT use scipy.ndimage / _nd_image.pyd
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.config_setting import setting_config
from engine import train_one_epoch, val_one_epoch
from loader import isic_loader
from models.MGA_UNet import MGA_UNet
from utils import get_logger, get_optimizer, get_scheduler, log_config_info, set_seed

warnings.filterwarnings('ignore', category=FutureWarning)


def surface_8(mask):
    """Return 8-connected inner boundary of a 2-D boolean foreground mask."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f'Expected 2-D mask, got shape {mask.shape}')
    p = np.pad(mask, 1, mode='constant', constant_values=False)
    h, w = mask.shape
    eroded = mask.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr != 0 or dc != 0:
                eroded &= p[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    return mask & ~eroded


def hd95_pixels(pred_mask, gt_mask):
    """Symmetric pooled 95th-percentile surface distance, in pixels.

    Both masks empty: 0. One empty: image diagonal. The latter is a
    finite, disclosed penalty (not an arbitrary silent omission).
    """
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    if pred.shape != gt.shape or pred.ndim != 2:
        raise ValueError('HD95 masks must have matching 2-D shapes')
    p_empty, g_empty = not pred.any(), not gt.any()
    if p_empty and g_empty:
        return 0.0, 'both_empty'
    if p_empty or g_empty:
        return float(math.hypot(*pred.shape)), 'one_empty'
    pxy = np.argwhere(surface_8(pred))
    gxy = np.argwhere(surface_8(gt))
    # cKDTree uses Euclidean distance in (row, col) pixel coordinates.
    pg = cKDTree(gxy).query(pxy, k=1, workers=1)[0]
    gp = cKDTree(pxy).query(gxy, k=1, workers=1)[0]
    return float(np.percentile(np.concatenate([pg, gp]), 95)), 'both_nonempty'


def save_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_manifest(folder, fold, datasets):
    rows = [
        {'fold': fold, 'role': role, 'image_id': Path(path).stem,
         'image_path': str(path)}
        for role, ds in datasets.items()
        for path in ds.file_list
    ]
    save_csv(folder / 'split_manifest.csv', rows)


def outer_evaluate_with_hd95(loader, dataset, model, criterion, config, fold, folder, logger):
    """ONE evaluation pass for outer fold: global overlap scores + per-image HD95."""
    model.eval()
    confusion = np.zeros(4, dtype=np.int64)  # TP, FP, FN, TN
    losses = []
    image_rows = []
    position = 0
    threshold = float(config.threshold)

    with torch.inference_mode():
        for images, masks in tqdm(loader, desc=f'Outer Fold {fold} (DSC/IoU/HD95)'):
            images = images.cuda(non_blocking=True).float()
            masks = masks.cuda(non_blocking=True).float()
            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            loss = criterion(outputs, masks)
            losses.append(float(loss.item()))

            predicted = (outputs.detach().cpu().numpy()[:, 0] >= threshold)
            actual = (masks.detach().cpu().numpy()[:, 0] >= 0.5)
            n = predicted.shape[0]
            for i in range(n):
                p, g = predicted[i], actual[i]
                tp = int(np.count_nonzero(p & g))
                fp = int(np.count_nonzero(p & ~g))
                fn = int(np.count_nonzero(~p & g))
                tn = int(np.count_nonzero(~p & ~g))
                confusion += (tp, fp, fn, tn)
                hd, empty_case = hd95_pixels(p, g)
                dice = 2 * tp / (2 * tp + fp + fn + 1e-6)
                iou = tp / (tp + fp + fn + 1e-6)
                path = dataset.file_list[position + i]
                image_rows.append({
                    'fold': fold, 'image_id': Path(path).stem,
                    'image_path': str(path), 'hd95_px': hd,
                    'hd95_empty_case': empty_case,
                    'image_dsc': float(dice), 'image_iou': float(iou),
                    'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn
                })
            position += n

    if position != len(dataset):
        raise RuntimeError(f'Outer evaluation processed {position} images, expected {len(dataset)}')
    tp, fp, fn, tn = map(int, confusion)
    eps = 1e-6
    hd_values = np.asarray([r['hd95_px'] for r in image_rows], dtype=np.float64)
    result = {
        'outer_test_loss': float(np.mean(losses)),
        'outer_test_iou': float(tp / (tp + fp + fn + eps)),
        'outer_test_dsc': float(2 * tp / (2 * tp + fp + fn + eps)),
        'outer_test_sp': float(tn / (tn + fp + eps)),
        'outer_test_se': float(tp / (tp + fn + eps)),
        'outer_test_acc': float((tp + tn) / (tp + tn + fp + fn + eps)),
        'outer_test_hd95_px': float(hd_values.mean()),
        'outer_test_hd95_px_sd_image': float(hd_values.std(ddof=1)) if len(hd_values) > 1 else 0.0,
        'outer_test_hd95_one_empty_count': sum(r['hd95_empty_case'] == 'one_empty' for r in image_rows),
        'outer_test_hd95_both_empty_count': sum(r['hd95_empty_case'] == 'both_empty' for r in image_rows),
    }
    save_csv(folder / 'outer_test_per_image_hd95.csv', image_rows)
    logger.info(f'Outer Fold {fold} (global DSC/IoU, image-mean HD95): {result}')
    print(f'Fold {fold} OUTER: DSC={result["outer_test_dsc"]:.6f}, '
          f'IoU={result["outer_test_iou"]:.6f}, '
          f'HD95={result["outer_test_hd95_px"]:.4f} px', flush=True)
    return result


def make_datasets(config, fold):
    args = dict(path_Data=config.data_path, fold_idx=fold, num_folds=config.k_folds,
                seed=config.seed, inner_fraction=config.inner_val_fraction)
    datasets = {
        'inner_train': isic_loader(**args, split_role='inner_train'),
        'inner_val': isic_loader(**args, split_role='inner_val'),
        'outer_test': isic_loader(**args, split_role='outer_test')
    }
    sets = {role: {Path(path).stem for path in ds.file_list}
            for role, ds in datasets.items()}
    if any(len(sets[role]) != len(ds.file_list) for role, ds in datasets.items()):
        raise RuntimeError('Duplicate image IDs within a split')
    if any(sets[a] & sets[b] for a, b in
           [('inner_train', 'inner_val'), ('inner_train', 'outer_test'),
            ('inner_val', 'outer_test')]):
        raise RuntimeError('Overlapping image IDs between split roles')
    return datasets


def init_model(config):
    c = config.model_config
    return MGA_UNet(num_classes=c['num_classes'], input_channels=c['input_channels'],
                    c_list=c['c_list'], bridge=c['bridge']).cuda()


def load_checkpoint_state(best_path, model):
    state = torch.load(best_path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    model.load_state_dict(state, strict=True)
    del state


def run_fold(config, fold, root, eval_only):
    set_seed(int(config.seed))
    folder = root / f'Fold_{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = folder / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)
    best_path = checkpoint_dir / 'best_inner_val.pth'
    logger = get_logger(f'R2Q1_HD95_fold_{fold}', str(folder / 'log'))
    log_config_info(config, logger)

    datasets = make_datasets(config, fold)
    save_manifest(folder, fold, datasets)
    train_ds, inner_ds, outer_ds = (datasets[x] for x in
                                  ('inner_train', 'inner_val', 'outer_test'))
    outer_loader = DataLoader(outer_ds, batch_size=16, shuffle=False,
                              num_workers=config.num_workers, drop_last=False,
                              pin_memory=True)
    model = init_model(config)
    import inspect
    print(f"[MODEL] source={inspect.getfile(MGA_UNet)}", flush=True)
    print(f"[DIAG] sync={os.environ.get('MGA_DEBUG_SYNC')} "
          f"torch={torch.__version__} cuda={torch.version.cuda} "
          f"workers={config.num_workers} batch={config.batch_size} "
          f"amp={config.amp}", flush=True)
    if fold == 0:
        print(f'Params = {sum(p.numel() for p in model.parameters()) / 1e6:.5f}M '
              '(THOP skipped)', flush=True)

    best_epoch = None
    best_inner_iou = None
    if not eval_only:
        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  shuffle=True, num_workers=config.num_workers,
                                  pin_memory=True, drop_last=False)
        inner_loader = DataLoader(inner_ds, batch_size=16, shuffle=False,
                                  num_workers=config.num_workers,
                                  pin_memory=True, drop_last=False)
        optimizer = get_optimizer(config, model)
        scheduler = get_scheduler(config, optimizer)
        scaler = GradScaler(enabled=bool(config.amp))
        best_inner_iou = -float('inf')
        history = []

        for epoch in range(1, config.epochs + 1):
            print(f'Fold {fold} | epoch {epoch}/{config.epochs}', flush=True)
            print(f"[TRAIN] fold={fold} epoch={epoch} ENTER", flush=True)
            train_one_epoch(train_loader, model, config.criterion, optimizer,
                            scheduler, epoch, logger, config, scaler=scaler)
            print(f"[TRAIN] fold={fold} epoch={epoch} RETURN", flush=True)
            print(f"[VAL] fold={fold} epoch={epoch} ENTER", flush=True)
            loss, iou, dsc, sp, se, acc = val_one_epoch(
                inner_loader, model, config.criterion, epoch, logger, config)
            print(f"[VAL] fold={fold} epoch={epoch} RETURN", flush=True)
            history.append({'epoch': epoch, 'inner_val_loss': float(loss),
                            'inner_val_iou': float(iou), 'inner_val_dsc': float(dsc),
                            'inner_val_sp': float(sp), 'inner_val_se': float(se),
                            'inner_val_acc': float(acc)})
            save_csv(folder / 'epoch_history.csv', history)
            if iou > best_inner_iou:
                # Keep checkpoint selection EXCLUSIVELY on inner validation IoU.
                torch.cuda.synchronize()
                cpu_state = {k: v.detach().cpu().clone()
                             for k, v in model.state_dict().items()}
                # Atomic replacement prevents a killed process from leaving a partial best.pth.
                tmp_path = checkpoint_dir / 'best_inner_val.tmp'
                torch.save(cpu_state, tmp_path)
                tmp_path.replace(best_path)
                del cpu_state
                best_inner_iou, best_epoch = float(iou), epoch
                print(f'Fold {fold}: best inner val IoU={iou:.6f} '
                      f'at epoch {epoch}', flush=True)
        del optimizer, scheduler, scaler
    else:
        if not best_path.exists():
            raise FileNotFoundError(f'Missing best checkpoint: {best_path}')
        old_result_path = folder / 'outer_test_result.json'
        if old_result_path.exists():
            old = json.loads(old_result_path.read_text(encoding='utf-8'))
            best_epoch = old.get('best_epoch')
            best_inner_iou = old.get('best_inner_val_iou')
        else:
            history_path = folder / 'epoch_history.csv'
            if history_path.exists():
                with history_path.open('r', encoding='utf-8-sig', newline='') as f:
                    history = list(csv.DictReader(f))
                if history:
                    selected = max(history, key=lambda row: float(row['inner_val_iou']))
                    best_epoch = int(selected['epoch'])
                    best_inner_iou = float(selected['inner_val_iou'])

    if not best_path.exists():
        raise FileNotFoundError(f'No inner-selected checkpoint for Fold {fold}')
    load_checkpoint_state(best_path, model)

    # Only ONE outer evaluation pass (DSC, IoU, HD95 together).
    metrics = outer_evaluate_with_hd95(
        outer_loader, outer_ds, model, config.criterion, config, fold, folder, logger)
    result = {
        'fold': fold, 'train_seed': int(config.seed) + fold,
        'split_seed': int(config.seed),
        'best_epoch': best_epoch,
        'best_inner_val_iou': best_inner_iou,
        'n_inner_train': len(train_ds),
        'n_inner_val': len(inner_ds),
        'n_outer_test': len(outer_ds),
        **metrics,
    }
    (folder / 'outer_test_result.json').write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    logger.info(f'Independent OUTER fold {fold} result: {result}')
    del model
    torch.cuda.empty_cache()
    return result


def aggregate_existing(root, config):
    """Aggregate ALL completed Fold_*/outer_test_result.json files in root."""
    results = []
    all_outer_ids = set()
    for fold in range(config.k_folds):
        folder = root / f'Fold_{fold}'
        result_path = folder / 'outer_test_result.json'
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if int(result['fold']) != fold:
            raise RuntimeError(f'Mismatching fold index in {result_path}')
        if 'outer_test_hd95_px' not in result:
            print(f'Fold {fold} result does not yet contain HD95; '
                  f'use --eval-only to add it', flush=True)
        results.append(result)
        manifest_path = folder / 'split_manifest.csv'
        if manifest_path.exists():
            with manifest_path.open('r', encoding='utf-8-sig', newline='') as f:
                fold_test_ids = {row['image_id'] for row in csv.DictReader(f)
                                 if row['role'] == 'outer_test'}
            if all_outer_ids & fold_test_ids:
                raise RuntimeError('Duplicate outer-test image IDs across folds')
            all_outer_ids.update(fold_test_ids)
    if not results:
        return

    save_csv(root / 'fold_results.csv', results, fields=list(dict.fromkeys(
        k for result in results for k in result)))
    summary = {
        'protocol': 'outer five-fold; 20% of outer training set for inner validation; '
                    'checkpoint by inner IoU; outer evaluation only after selection',
        'hd95_definition': '8-connected inner surface; symmetric pooled nearest-surface '
                           'Euclidean distance 95th percentile, pixel units; both-empty=0, '
                           'one-empty=image diagonal',
        'n_completed_folds': len(results),
        'folds': results,
    }
    for metric in ('outer_test_dsc', 'outer_test_iou', 'outer_test_sp',
                   'outer_test_se', 'outer_test_acc', 'outer_test_hd95_px'):
        vals = [float(r[metric]) for r in results if metric in r]
        if vals:
            summary[metric + '_mean'] = float(np.mean(vals))
            summary[metric + '_sd_sample'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    (root / 'final_result.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\nCompleted fold summary:', len(results), '/', config.k_folds)
    for metric in ('outer_test_dsc', 'outer_test_iou', 'outer_test_hd95_px'):
        if metric + '_mean' in summary:
            print(f'  {metric}: {summary[metric + "_mean"]:.6f} '
                  f'+/- {summary[metric + "_sd_sample"]} (SD)', flush=True)
    print('Outputs:', root, flush=True)
    if len(results) < config.k_folds:
        print('NOTE: partial fold summary; do not report as full 5-fold statistics.', flush=True)


def main():
    parser = argparse.ArgumentParser(description='ISIC2018 R2Q1 training + auto HD95')
    parser.add_argument('--start-fold', type=int, default=0,
                        help='0-based start fold (inclusive)')
    parser.add_argument('--end-fold', type=int, default=5,
                        help='end fold (exclusive); 5 means all folds')
    parser.add_argument('--results-dir', type=str, default=None,
                        help='explicit existing output directory; use to preserve prior folds')
    parser.add_argument('--eval-only', action='store_true',
                        help='evaluate existing best_inner_val.pth; no training')
    args = parser.parse_args()
    config = setting_config
    if config.datasets not in ('ISIC2018', 'ISIC20181'):
        raise ValueError(f'ISIC2018 only, received {config.datasets!r}')
    data_dir = Path(config.data_path)
    if not (data_dir / 'images').is_dir() or not (data_dir / 'masks').is_dir():
        raise FileNotFoundError(f'Expected images/ and masks/ under {data_dir}')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this project')
    if not (0 <= args.start_fold < args.end_fold <= config.k_folds):
        raise ValueError('Invalid fold range')
    if args.eval_only and not args.results_dir:
        raise ValueError('--eval-only requires --results-dir containing saved Fold folders')

    root = Path(args.results_dir or config.work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print('Output:', root, flush=True)
    print('Protocol: outer 5-fold + inner holdout; auto outer HD95', flush=True)
    print('Mode:', 'EVALUATE SAVED CHECKPOINTS' if args.eval_only else 'TRAIN + EVALUATE', flush=True)
    for fold in range(args.start_fold, args.end_fold):
        print(f'\n======== Fold {fold} ========', flush=True)
        run_fold(config, fold, root, eval_only=args.eval_only)
        aggregate_existing(root, config)  # persist partial result after EACH completed fold
    aggregate_existing(root, config)


if __name__ == '__main__':
    main()
