from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


class CSRNetDataset(Dataset):
    """
    ShanghaiTech Part A loader.

    Training:
      - 9 logical samples/image: 4 fixed quarter crops + 5 random crops.
      - Random scale 0.75-1.25 is applied to the 5 random crops.
      - Image and density are transformed identically.
      - Density is renormalized so the full scaled density preserves count.
      - Horizontal flip is synchronized.

    Validation:
      - Full resolution, no crop/scale/flip.
    """
    def __init__(
        self, image_dir, density_dir, indices=None, training=True,
        horizontal_flip_prob=0.5, scale_min=0.75, scale_max=1.25
    ):
        self.image_dir = Path(image_dir)
        self.density_dir = Path(density_dir)
        self.training = training
        self.horizontal_flip_prob = horizontal_flip_prob
        self.scale_min = scale_min
        self.scale_max = scale_max

        all_images = sorted(self.image_dir.glob("*.jpg"))
        self.image_files = all_images if indices is None else [all_images[i] for i in indices]
        if not self.image_files:
            raise RuntimeError(f"No images found in: {self.image_dir}")

        self.samples_per_image = 9 if training else 1

    def __len__(self):
        return len(self.image_files) * self.samples_per_image

    def _load_image_and_density(self, image_path):
        density_path = self.density_dir / f"{image_path.stem}.npy"
        if not density_path.exists():
            raise FileNotFoundError(f"Density map not found:\n{density_path}")

        image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        density = np.load(density_path).astype(np.float32)
        if density.ndim == 3:
            density = np.squeeze(density)
        if density.ndim != 2:
            raise ValueError(f"Invalid density shape for {image_path.name}: {density.shape}")
        if not np.isfinite(density).all():
            raise ValueError(f"Density map contains NaN/Inf values: {density_path}")
        if np.any(density < -1e-6):
            raise ValueError(f"Density map contains negative values: {density_path}")

        if image.shape[1:] != density.shape:
            raise ValueError(
                f"Image/density size mismatch for {image_path.name}: "
                f"image={image.shape[1:]}, density={density.shape}"
            )
        return image, density

    @staticmethod
    def _get_crop_size(height, width):
        crop_h = (height // 2) // 8 * 8
        crop_w = (width // 2) // 8 * 8
        if crop_h < 8 or crop_w < 8:
            raise ValueError(f"Image is too small for quarter crop: {width}x{height}")
        return crop_h, crop_w

    @staticmethod
    def _fixed_crop_coordinates(height, width, crop_h, crop_w):
        return [
            (0, 0),
            (0, width - crop_w),
            (height - crop_h, 0),
            (height - crop_h, width - crop_w),
        ]

    @staticmethod
    def _random_crop_coordinates(height, width, crop_h, crop_w):
        return random.randint(0, height - crop_h), random.randint(0, width - crop_w)

    @staticmethod
    def _crop(image, density, top, left, crop_h, crop_w):
        return (
            image[:, top:top + crop_h, left:left + crop_w],
            density[top:top + crop_h, left:left + crop_w],
        )

    @staticmethod
    def _horizontal_flip(image, density):
        return np.flip(image, axis=2).copy(), np.flip(density, axis=1).copy()

    @staticmethod
    def _normalize_image(image):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        return (image - mean) / std

    @staticmethod
    def _resize_image(image, new_h, new_w):
        t = torch.from_numpy(image).unsqueeze(0)
        return F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)[0].numpy()

    @staticmethod
    def _resize_density_count_preserving(density, new_h, new_w):
        original_count = float(np.sum(density, dtype=np.float64))
        t = torch.from_numpy(density).unsqueeze(0).unsqueeze(0)
        resized = F.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)[0, 0].numpy()
        resized = np.maximum(resized, 0.0).astype(np.float32)

        resized_count = float(np.sum(resized, dtype=np.float64))
        if original_count > 0.0 and resized_count > 1e-12:
            resized *= np.float32(original_count / resized_count)
        return resized

    def _apply_random_scale(self, image, density):
        h, w = image.shape[1:]
        scale = random.uniform(self.scale_min, self.scale_max)

        # Keep dimensions compatible with CSRNet's 1/8 output.
        new_h = max(8, int(round(h * scale / 8.0)) * 8)
        new_w = max(8, int(round(w * scale / 8.0)) * 8)

        image_scaled = self._resize_image(image, new_h, new_w)
        density_scaled = self._resize_density_count_preserving(density, new_h, new_w)

        # Automatic integrity check.
        before = float(np.sum(density, dtype=np.float64))
        after = float(np.sum(density_scaled, dtype=np.float64))
        if before > 0 and abs(after - before) > 0.01:
            raise RuntimeError(
                f"Scale augmentation count mismatch: {before:.6f} -> {after:.6f}"
            )
        return image_scaled, density_scaled

    def __getitem__(self, index):
        image_index = index // self.samples_per_image
        crop_index = index % self.samples_per_image
        image_path = self.image_files[image_index]
        image, density = self._load_image_and_density(image_path)

        if not self.training:
            image = self._normalize_image(image)
            return (
                torch.from_numpy(image).float(),
                torch.from_numpy(density).unsqueeze(0).float(),
                image_path.name,
            )

        # Apply scale only to random crops. Fixed quadrants remain original-scale.
        if crop_index >= 4:
            image, density = self._apply_random_scale(image, density)

        height, width = image.shape[1:]
        crop_h, crop_w = self._get_crop_size(height, width)

        if crop_index < 4:
            top, left = self._fixed_crop_coordinates(height, width, crop_h, crop_w)[crop_index]
        else:
            top, left = self._random_crop_coordinates(height, width, crop_h, crop_w)

        image, density = self._crop(image, density, top, left, crop_h, crop_w)

        if random.random() < self.horizontal_flip_prob:
            image, density = self._horizontal_flip(image, density)

        image = self._normalize_image(image)
        return (
            torch.from_numpy(image).float(),
            torch.from_numpy(density).unsqueeze(0).float(),
            image_path.name,
        )


def create_train_val_datasets(image_dir, density_dir, validation_ratio=0.10, seed=42):
    image_dir = Path(image_dir)
    all_images = sorted(image_dir.glob("*.jpg"))
    if not all_images:
        raise RuntimeError(f"No images found in {image_dir}")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be strictly between 0 and 1")
    if len(all_images) < 2:
        raise ValueError("At least two images are required for a train/validation split")

    indices = list(range(len(all_images)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    validation_count = max(1, int(len(indices) * validation_ratio))
    val_indices = indices[:validation_count]
    train_indices = indices[validation_count:]

    return (
        CSRNetDataset(image_dir, density_dir, train_indices, training=True),
        CSRNetDataset(image_dir, density_dir, val_indices, training=False),
    )


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent
    train_ds, val_ds = create_train_val_datasets(
        ROOT / "dataset" / "ShanghaiTech" / "part_A" / "train_data" / "images",
        ROOT / "density_maps",
    )
    print("Training samples:", len(train_ds))
    print("Validation images:", len(val_ds))
    img, den, name = train_ds[4]
    print("Scaled/random training sample:", name, img.shape, den.shape, den.sum().item())
