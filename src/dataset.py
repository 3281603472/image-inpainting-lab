from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_rgb_tensor(path: Path, image_size: int | None = None) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if image_size is not None:
        img = img.resize((image_size, image_size), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_mask_tensor(path: Path, image_size: int | None = None) -> torch.Tensor:
    img = Image.open(path).convert("L")
    if image_size is not None:
        img = img.resize((image_size, image_size), Image.NEAREST)
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr > 0.5).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0)


class InpaintingDataset(Dataset):
    """
    Expected directory:

    split_dir/
    ├── clean/
    ├── damaged/
    └── mask/

    File naming:
    xxx_clean.png
    xxx_damaged.png
    xxx_mask.png
    """

    def __init__(self, split_dir: str | Path, image_size: int | None = None):
        self.split_dir = Path(split_dir)
        self.clean_dir = self.split_dir / "clean"
        self.damaged_dir = self.split_dir / "damaged"
        self.mask_dir = self.split_dir / "mask"
        self.image_size = image_size

        if not self.damaged_dir.exists():
            raise FileNotFoundError(f"Missing damaged dir: {self.damaged_dir}")

        self.damaged_paths = sorted(self.damaged_dir.glob("*_damaged.png"))
        if len(self.damaged_paths) == 0:
            raise RuntimeError(f"No *_damaged.png found in {self.damaged_dir}")

    def __len__(self) -> int:
        return len(self.damaged_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        damaged_path = self.damaged_paths[idx]
        stem = damaged_path.name.replace("_damaged.png", "")

        clean_path = self.clean_dir / f"{stem}_clean.png"
        mask_path = self.mask_dir / f"{stem}_mask.png"

        if not clean_path.exists():
            raise FileNotFoundError(f"Missing clean image: {clean_path}")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask image: {mask_path}")

        damaged = load_rgb_tensor(damaged_path, self.image_size)
        clean = load_rgb_tensor(clean_path, self.image_size)
        mask = load_mask_tensor(mask_path, self.image_size)

        x = torch.cat([damaged, mask], dim=0)

        return {
            "input": x,
            "damaged": damaged,
            "mask": mask,
            "clean": clean,
            "stem": stem,
        }
