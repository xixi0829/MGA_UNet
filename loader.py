import glob
import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance
import torch.nn.functional as F
from split_protocol import make_three_way_split


# Keep the original augmentation protocol for the baseline experiment.
# For a controlled elastic-ablation run, set to 0.25 or 0.0 and leave other settings fixed.
ELASTIC_PROBABILITY = 0.50


class ImageMaskDataset(Dataset):
    def __init__(self, image_dir, mask_dir, file_list=None, transform=None, mask_transform=None, train=True,
                 img_size=(256, 256)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.train = train
        self.img_size = img_size

        if file_list is not None:
            self.valid_files = file_list
        else:
            self.valid_files = []
            for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
                self.valid_files.extend(glob.glob(os.path.join(image_dir, ext)))

        # 减少打印干扰，只在初始化时打印一次即可
        # print(f"[{'Train' if train else 'Val'}] Loaded {len(self.valid_files)} images.")

    def get_mask_path(self, image_path):
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        mask_candidates = [
            os.path.join(self.mask_dir, name + '.png'),
            os.path.join(self.mask_dir, name + '.jpg'),
            os.path.join(self.mask_dir, name + '_segmentation.png'),
            os.path.join(self.mask_dir, name + '_mask.jpg'),
            os.path.join(self.mask_dir, name + '_lesion.png')
        ]
        for mask_path in mask_candidates:
            if os.path.exists(mask_path):
                return mask_path
        return os.path.join(self.mask_dir, name + '.png')

    def __len__(self):
        return len(self.valid_files)

    def __getitem__(self, idx):
        image_path = self.valid_files[idx]
        mask_path = self.get_mask_path(image_path)
        try:
            image = Image.open(image_path).convert('RGB')
            mask = Image.open(mask_path).convert('L')
        except Exception as e:
            # Do not silently replace broken samples with all-black image/mask pairs.
            raise RuntimeError(
                f"Failed to load image/mask pair: image={image_path}, mask={mask_path}"
            ) from e

        image = image.resize(self.img_size, Image.BILINEAR)
        mask = mask.resize(self.img_size, Image.NEAREST)
        image = np.array(image)
        mask = np.array(mask)

        if self.train:
            image, mask = self.apply_augmentations(image, mask)

        image = self.normalize_image(image)
        mask = self.normalize_mask(mask)

        image = torch.from_numpy(image).float().permute(2, 0, 1)
        mask = torch.from_numpy(mask).float().unsqueeze(0)

        return image, mask

    def normalize_image(self, image):
        return image / 255.0

    def normalize_mask(self, mask):
        return np.where(mask > 128, 1.0, 0.0)

    @staticmethod
    def _elastic_transform(image, mask, alpha, sigma):
        """CPU-only displacement field and resampling, without SciPy ndimage.

        Matches the original intent: Gaussian-smoothed uniform noise, zero
        padding, bilinear RGB interpolation and nearest-neighbor mask sampling.
        Unlike SciPy, grid_sample uses a different boundary/interpolation
        implementation, so values are not exactly bit-for-bit identical.
        """
        h, w = mask.shape
        # Same random noise distribution and number of random draws as before.
        dx_np = (np.random.rand(h, w) * 2.0 - 1.0).astype(np.float32)
        dy_np = (np.random.rand(h, w) * 2.0 - 1.0).astype(np.float32)

        radius = int(4.0 * sigma + 0.5)
        t = torch.arange(-radius, radius + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (t / sigma) ** 2)
        kernel = kernel / kernel.sum()
        kernel_x = kernel.reshape(1, 1, 1, -1)
        kernel_y = kernel.reshape(1, 1, -1, 1)

        # SciPy gaussian_filter(..., mode='constant', cval=0) equivalent
        # zero-padded separable Gaussian convolution to float32 precision.
        noise = torch.from_numpy(np.stack([dx_np, dy_np])).unsqueeze(0)
        noise = noise.reshape(2, 1, h, w)
        with torch.no_grad():
            smooth = F.conv2d(F.pad(noise, (radius, radius, 0, 0)), kernel_x)
            smooth = F.conv2d(F.pad(smooth, (0, 0, radius, radius)), kernel_y)
            displacement = smooth.reshape(1, 2, h, w) * float(alpha)

            ys, xs = torch.meshgrid(
                torch.arange(h, dtype=torch.float32),
                torch.arange(w, dtype=torch.float32),
                indexing='ij'
            )
            x = xs + displacement[0, 0]
            y = ys + displacement[0, 1]
            grid = torch.stack((2.0 * x / max(w - 1, 1) - 1.0,
                                2.0 * y / max(h - 1, 1) - 1.0), dim=-1).unsqueeze(0)

            image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0).float()
            mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).unsqueeze(0).float()
            warped_image = F.grid_sample(image_tensor, grid, mode='bilinear',
                                         padding_mode='zeros', align_corners=True)
            warped_mask = F.grid_sample(mask_tensor, grid, mode='nearest',
                                        padding_mode='zeros', align_corners=True)

        # Match the original uint8 image/mask representation before normalization.
        image_out = warped_image.squeeze(0).permute(1, 2, 0).numpy().clip(0, 255).astype(np.uint8)
        mask_out = warped_mask.squeeze(0).squeeze(0).numpy().clip(0, 255).astype(np.uint8)
        return image_out, mask_out

    def apply_augmentations(self, image, mask):
        # Preserve augmentation probabilities and parameters from original code.
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()
        if random.random() > 0.5:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()
        if random.random() > 0.5:
            pil_img = Image.fromarray(image.astype('uint8'), 'RGB')
            if random.random() > 0.5:
                pil_img = ImageEnhance.Brightness(pil_img).enhance(random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                pil_img = ImageEnhance.Contrast(pil_img).enhance(random.uniform(0.8, 1.2))
            if random.random() > 0.5:
                pil_img = ImageEnhance.Color(pil_img).enhance(random.uniform(0.8, 1.2))
            image = np.array(pil_img)
        if random.random() > 0.5:
            angle = random.uniform(-30, 30)
            # Pillow positive angle rotates counterclockwise, like scipy.ndimage.rotate.
            image = np.array(Image.fromarray(image.astype(np.uint8), 'RGB').rotate(
                angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0)))
            mask = np.array(Image.fromarray(mask.astype(np.uint8), 'L').rotate(
                angle, resample=Image.NEAREST, expand=False, fillcolor=0))
        if random.random() < ELASTIC_PROBABILITY:
            alpha = random.uniform(30.0, 50.0)
            sigma = random.uniform(4.0, 6.0)
            image, mask = self._elastic_transform(image, mask, alpha, sigma)
        return image, mask


class isic_loader(Dataset):
    """Original five-fold interface plus independent three-way protocol for R2Q1.

    split_role: 'inner_train', 'inner_val', or 'outer_test' triggers the new protocol.
    split_role=None retains the old behavior (for other scripts).
    """
    def __init__(self, path_Data, train=True, fold_idx=0, num_folds=5,
                 seed=42, test_mode=False, split_role=None, inner_fraction=0.20):
        super().__init__()
        full_image_dir = os.path.join(path_Data, 'images')
        full_mask_dir = os.path.join(path_Data, 'masks')
        all_files = []
        for ext in ['*.png', '*.jpg', '*.jpeg', '*.bmp']:
            all_files.extend(glob.glob(os.path.join(full_image_dir, ext)))
        all_files.sort()
        if not all_files:
            raise FileNotFoundError(f'No images found in {full_image_dir}')

        if split_role is not None:
            if test_mode:
                raise ValueError('test_mode cannot be combined with split_role')
            splits = make_three_way_split(all_files, fold_idx, num_folds, seed,
                                          inner_fraction)
            if split_role not in splits:
                raise ValueError(f'Unknown split_role: {split_role}')
            self.file_list = splits[split_role]
            augment = split_role == 'inner_train'
            print(f'[Fold {fold_idx} / {split_role}] {len(self.file_list)} images')
        elif test_mode:
            self.file_list = all_files
            augment = False
        else:
            # Legacy behavior, retained for compatibility only.
            shuffled = all_files.copy()
            random.Random(seed).shuffle(shuffled)
            block = len(shuffled) // num_folds
            lo = fold_idx * block
            hi = len(shuffled) if fold_idx == num_folds - 1 else (fold_idx + 1) * block
            self.file_list = (shuffled[:lo] + shuffled[hi:]) if train else shuffled[lo:hi]
            augment = train

        self.dataset = ImageMaskDataset(
            image_dir=full_image_dir, mask_dir=full_mask_dir,
            file_list=self.file_list, train=augment, img_size=(256, 256))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]
