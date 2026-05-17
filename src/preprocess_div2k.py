import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def list_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])


def load_rgb(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def save_img(path: Path, arr: np.ndarray) -> None:
    if arr.ndim == 2:
        Image.fromarray(arr.astype(np.uint8)).save(path)
    else:
        Image.fromarray(arr.astype(np.uint8)).save(path)


def resize_if_needed(img: np.ndarray, patch_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h >= patch_size and w >= patch_size:
        return img
    scale = patch_size / min(h, w)
    new_w = int(w * scale) + 1
    new_h = int(h * scale) + 1
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def random_crop(img: np.ndarray, patch_size: int) -> np.ndarray:
    img = resize_if_needed(img, patch_size)
    h, w = img.shape[:2]
    top = random.randint(0, h - patch_size)
    left = random.randint(0, w - patch_size)
    return img[top:top + patch_size, left:left + patch_size]


def center_crop(img: np.ndarray, patch_size: int) -> np.ndarray:
    img = resize_if_needed(img, patch_size)
    h, w = img.shape[:2]
    top = (h - patch_size) // 2
    left = (w - patch_size) // 2
    return img[top:top + patch_size, left:left + patch_size]


def generate_scratch_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    num_lines = random.randint(3, 10)

    for _ in range(num_lines):
        x = random.randint(0, size - 1)
        y = random.randint(0, size - 1)
        points = [(x, y)]

        for _ in range(random.randint(3, 8)):
            x = int(np.clip(x + random.randint(-50, 50), 0, size - 1))
            y = int(np.clip(y + random.randint(-50, 50), 0, size - 1))
            points.append((x, y))

        thickness = random.randint(2, 8)
        for i in range(len(points) - 1):
            cv2.line(mask, points[i], points[i + 1], 255, thickness)

    if random.random() < 0.5:
        k = random.choice([3, 5])
        mask = cv2.dilate(mask, np.ones((k, k), np.uint8), iterations=1)

    return mask


def generate_stain_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)

    for _ in range(random.randint(2, 6)):
        center = (random.randint(0, size - 1), random.randint(0, size - 1))
        axes = (
            random.randint(max(4, size // 25), max(8, size // 6)),
            random.randint(max(4, size // 25), max(8, size // 6)),
        )
        angle = random.randint(0, 180)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)

    k = random.choice([9, 15, 21])
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    _, mask = cv2.threshold(mask, 45, 255, cv2.THRESH_BINARY)
    return mask.astype(np.uint8)


def generate_block_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)

    if random.random() < 0.5:
        x1 = random.randint(0, int(size * 0.7))
        y1 = random.randint(0, int(size * 0.7))
        x2 = random.randint(x1 + size // 10, min(size, x1 + size // 2))
        y2 = random.randint(y1 + size // 10, min(size, y1 + size // 2))
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    else:
        cx = random.randint(size // 4, size * 3 // 4)
        cy = random.randint(size // 4, size * 3 // 4)
        radius = random.randint(size // 8, size // 3)
        pts = []
        n = random.randint(5, 9)
        for i in range(n):
            theta = 2 * np.pi * i / n
            r = radius * random.uniform(0.45, 1.25)
            x = int(np.clip(cx + r * np.cos(theta), 0, size - 1))
            y = int(np.clip(cy + r * np.sin(theta), 0, size - 1))
            pts.append([x, y])
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)

    return mask


def generate_mask(size: int, mask_type: str) -> tuple[np.ndarray, str]:
    if mask_type == "mixed":
        mask_type = random.choices(
            ["scratch", "stain", "block"],
            weights=[0.5, 0.3, 0.2],
            k=1
        )[0]

    if mask_type == "scratch":
        return generate_scratch_mask(size), mask_type
    if mask_type == "stain":
        return generate_stain_mask(size), mask_type
    if mask_type == "block":
        return generate_block_mask(size), mask_type

    raise ValueError(f"Unknown mask_type: {mask_type}")


def make_damaged(clean: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mixed":
        mode = random.choice(["white", "black", "stain"])

    m = (mask.astype(np.float32) / 255.0)[..., None]
    clean_f = clean.astype(np.float32)

    if mode == "white":
        fill = np.ones_like(clean_f) * 255.0
        damaged = clean_f * (1 - m) + fill * m
    elif mode == "black":
        fill = np.zeros_like(clean_f)
        damaged = clean_f * (1 - m) + fill * m
    elif mode == "stain":
        fill = np.zeros_like(clean_f)
        fill[..., 0] = 180
        fill[..., 1] = 140
        fill[..., 2] = 80
        alpha = random.uniform(0.35, 0.75)
        damaged = clean_f * (1 - alpha * m) + fill * (alpha * m)
    else:
        raise ValueError(f"Unknown damage_mode: {mode}")

    return np.clip(damaged, 0, 255).astype(np.uint8)


def process_split(
    image_paths: list[Path],
    split: str,
    output_dir: Path,
    patch_size: int,
    patches_per_image: int,
    mask_type: str,
    damage_mode: str,
    seed: int,
) -> None:
    random.seed(seed)
    np.random.seed(seed)

    clean_dir = output_dir / split / "clean"
    damaged_dir = output_dir / split / "damaged"
    mask_dir = output_dir / split / "mask"
    for d in [clean_dir, damaged_dir, mask_dir]:
        ensure_dir(d)

    sample_id = 0
    for path in tqdm(image_paths, desc=f"Processing {split}"):
        img = load_rgb(path)
        for _ in range(patches_per_image):
            clean = random_crop(img, patch_size) if split == "train" else center_crop(img, patch_size)
            mask, real_mask_type = generate_mask(patch_size, mask_type)
            damaged = make_damaged(clean, mask, damage_mode)

            stem = f"{split}_{sample_id:06d}_{real_mask_type}"
            save_img(clean_dir / f"{stem}_clean.png", clean)
            save_img(damaged_dir / f"{stem}_damaged.png", damaged)
            save_img(mask_dir / f"{stem}_mask.png", mask)
            sample_id += 1

    print(f"{split}: generated {sample_id} samples at {output_dir / split}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess DIV2K for image inpainting.")
    parser.add_argument("--train_dir", required=True, type=str)
    parser.add_argument("--val_dir", required=True, type=str)
    parser.add_argument("--output_dir", default="data/processed", type=str)
    parser.add_argument("--patch_size", default=256, type=int)
    parser.add_argument("--train_patches_per_image", default=5, type=int)
    parser.add_argument("--val_patches_per_image", default=1, type=int)
    parser.add_argument("--test_patches_per_image", default=1, type=int)
    parser.add_argument("--max_train_images", default=200, type=int)
    parser.add_argument("--max_val_images", default=50, type=int)
    parser.add_argument("--max_test_images", default=50, type=int)
    parser.add_argument("--mask_type", default="mixed", choices=["mixed", "scratch", "stain", "block"])
    parser.add_argument("--damage_mode", default="mixed", choices=["mixed", "white", "black", "stain"])
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    train_paths = list_images(Path(args.train_dir))
    valid_paths = list_images(Path(args.val_dir))

    if args.max_train_images != -1:
        train_paths = train_paths[:args.max_train_images]

    max_val = None if args.max_val_images == -1 else args.max_val_images
    max_test = None if args.max_test_images == -1 else args.max_test_images

    val_paths = valid_paths[:max_val] if max_val is not None else valid_paths
    if max_test is None:
        test_paths = valid_paths
    else:
        start = len(val_paths)
        test_paths = valid_paths[start:start + max_test]
        if len(test_paths) == 0:
            test_paths = valid_paths[:max_test]

    output_dir = Path(args.output_dir)
    process_split(train_paths, "train", output_dir, args.patch_size, args.train_patches_per_image,
                  args.mask_type, args.damage_mode, args.seed)
    process_split(val_paths, "val", output_dir, args.patch_size, args.val_patches_per_image,
                  args.mask_type, args.damage_mode, args.seed + 1)
    process_split(test_paths, "test", output_dir, args.patch_size, args.test_patches_per_image,
                  args.mask_type, args.damage_mode, args.seed + 2)


if __name__ == "__main__":
    main()
