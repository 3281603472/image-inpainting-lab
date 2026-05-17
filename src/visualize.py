import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_rgb(path: Path, size: tuple[int, int] | None = None) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if size is not None:
        img = img.resize(size, Image.BICUBIC)
    return img


def load_mask_as_rgb(path: Path, size: tuple[int, int] | None = None) -> Image.Image:
    img = Image.open(path).convert("L")
    if size is not None:
        img = img.resize(size, Image.NEAREST)
    arr = np.array(img)
    rgb = np.stack([arr, arr, arr], axis=2)
    return Image.fromarray(rgb.astype(np.uint8))


def get_stem(path: Path, suffix: str) -> str:
    return path.name.replace(suffix, "")


def find_file(folder: Path, stem: str) -> Path | None:
    candidates = []
    for ext in IMG_EXTS:
        candidates += list(folder.glob(f"{stem}*{ext}"))
    return sorted(candidates)[0] if candidates else None


def add_title(img: Image.Image, title: str, title_h: int = 32) -> Image.Image:
    w, h = img.size
    canvas = Image.new("RGB", (w, h + title_h), (255, 255, 255))
    canvas.paste(img, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill=(0, 0, 0))
    return canvas


def concat_h(images: list[Image.Image]) -> Image.Image:
    heights = [img.height for img in images]
    widths = [img.width for img in images]
    canvas = Image.new("RGB", (sum(widths), max(heights)), (255, 255, 255))
    x = 0
    for img in images:
        canvas.paste(img, (x, 0))
        x += img.width
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_dir", default=None)
    parser.add_argument("--damaged_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--pred_dirs", nargs="+", required=True)
    parser.add_argument("--method_names", nargs="+", required=True)
    parser.add_argument("--output_dir", default="outputs/comparisons")
    parser.add_argument("--max_images", default=-1, type=int)
    args = parser.parse_args()

    if len(args.pred_dirs) != len(args.method_names):
        raise ValueError("--pred_dirs and --method_names must have the same length")

    damaged_dir = Path(args.damaged_dir)
    mask_dir = Path(args.mask_dir)
    clean_dir = Path(args.clean_dir) if args.clean_dir else None
    pred_dirs = [Path(p) for p in args.pred_dirs]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    damaged_paths = sorted([p for p in damaged_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if args.max_images != -1:
        damaged_paths = damaged_paths[:args.max_images]

    for damaged_path in tqdm(damaged_paths, desc="Make comparison figures"):
        stem = get_stem(damaged_path, "_damaged" + damaged_path.suffix)

        damaged = load_rgb(damaged_path)
        size = damaged.size

        panels = []

        if clean_dir is not None:
            clean_path = clean_dir / f"{stem}_clean.png"
            if clean_path.exists():
                panels.append(add_title(load_rgb(clean_path, size), "Clean"))

        panels.append(add_title(damaged, "Damaged"))

        mask_path = mask_dir / f"{stem}_mask.png"
        if mask_path.exists():
            panels.append(add_title(load_mask_as_rgb(mask_path, size), "Mask"))

        for pred_dir, name in zip(pred_dirs, args.method_names):
            pred_path = find_file(pred_dir, stem)
            if pred_path is not None:
                panels.append(add_title(load_rgb(pred_path, size), name))

        if len(panels) == 0:
            continue

        fig = concat_h(panels)
        fig.save(output_dir / f"{stem}_comparison.png")

    print(f"Saved comparison figures to: {output_dir}")


if __name__ == "__main__":
    main()
