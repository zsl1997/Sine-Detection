"""Dataset and preprocessing for sine-embedded patch classification."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


INPUT_SIZE = 256
PATCH_SIZE = 64
PERIOD = 8.0
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def sine_embedding(rgb, period=PERIOD):
    """Embed 8-bit RGB channel-wise and truncate the rescaled response."""
    response = np.sin(2 * np.pi * rgb.astype(np.float32) / period)
    return ((response + 1) * 127.5).astype(np.uint8)


def structural_energy(patch):
    """Sum absolute horizontal, vertical and both diagonal differences."""
    a = np.asarray(patch, dtype=np.int64)
    return int(
        np.abs(a[:, :-1] - a[:, 1:]).sum()
        + np.abs(a[:-1] - a[1:]).sum()
        + np.abs(a[:-1, :-1] - a[1:, 1:]).sum()
        + np.abs(a[1:, :-1] - a[:-1, 1:]).sum()
    )


def select_sine_patch(image, input_size=INPUT_SIZE, patch_size=PATCH_SIZE, period=PERIOD):
    """Choose the first maximum-energy crop among the sampled candidates."""
    embedded = Image.fromarray(sine_embedding(np.asarray(image), period))
    if min(embedded.size) < patch_size:
        embedded = transforms.Resize((input_size, input_size))(embedded)
    crop = transforms.RandomCrop(patch_size)
    count = (input_size // patch_size) ** 2
    selected = max((crop(embedded) for _ in range(count)), key=structural_energy)
    return cv2.resize(np.asarray(selected), (input_size, input_size), interpolation=cv2.INTER_LINEAR)


def sine_preprocessing(image):
    tensor = transforms.functional.to_tensor(select_sine_patch(image))
    return transforms.functional.normalize(tensor, MEAN, STD)


class ImageFolderPair(Dataset):
    """Load images recursively from separate real and generated folders."""

    def __init__(self, real_folder, fake_folder):
        self.samples = []
        for folder, label in ((real_folder, 0), (fake_folder, 1)):
            root = Path(folder).resolve(strict=True)
            if not root.is_dir():
                raise NotADirectoryError(root)
            files = sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if not files:
                raise ValueError(f'No supported images in: {root}')
            self.samples.extend((path, label) for path in files)
        if len({path.resolve() for path, _ in self.samples}) != len(self.samples):
            raise ValueError('At least one image appears more than once across the input folders.')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                rgb = image.convert('RGB')
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Could not decode {path}. Remove or replace it before evaluating this split.') from exc
        return sine_preprocessing(rgb), label, str(path)
