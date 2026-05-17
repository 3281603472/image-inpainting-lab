import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_rgb(path: Path, image_size: tuple[int, int] | None = None) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    if image_size is not None:
        img = img.resize(image_size, Image.BICUBIC)
    return np.array(img).astype(np.float32) / 255.0


def get_stem_from_clean(path: Path) -> str:
    return path.name.replace("_clean.png", "").replace("_clean.jpg", "").replace("_clean.jpeg", "")


def find_prediction(pred_dir: Path, stem: str) -> Path | None:
    candidates = list(pred_dir.glob(f"{stem}*.png")) + list(pred_dir.glob(f"{stem}*.jpg")) + list(pred_dir.glob(f"{stem}*.jpeg"))
    if len(candidates) == 0:
        return None
    return sorted(candidates)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_dir", required=True)
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--output_csv", default="outputs/metrics.csv")
    args = parser.parse_args()

    clean_dir = Path(args.clean_dir)
    pred_dir = Path(args.pred_dir)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    clean_paths = sorted([p for p in clean_dir.iterdir() if p.suffix.lower() in IMG_EXTS])

    rows = []
    missing = 0

    for clean_path in tqdm(clean_paths, desc="Evaluate"):
        stem = get_stem_from_clean(clean_path)
        pred_path = find_prediction(pred_dir, stem)
        if pred_path is None:
            missing += 1
            continue

        clean = load_rgb(clean_path)
        pred = load_rgb(pred_path, image_size=(clean.shape[1], clean.shape[0]))

        psnr = peak_signal_noise_ratio(clean, pred, data_range=1.0)
        ssim = structural_similarity(clean, pred, channel_axis=2, data_range=1.0)

        rows.append({
            "image_id": stem,
            "prediction": pred_path.name,
            "psnr": f"{psnr:.6f}",
            "ssim": f"{ssim:.6f}",
        })

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "prediction", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    if rows:
        psnr_mean = np.mean([float(r["psnr"]) for r in rows])
        ssim_mean = np.mean([float(r["ssim"]) for r in rows])
        print(f"Evaluated {len(rows)} images. Missing={missing}")
        print(f"Mean PSNR={psnr_mean:.4f}, Mean SSIM={ssim_mean:.4f}")
    else:
        print(f"No predictions matched. Missing={missing}")

    print(f"Saved metrics to: {output_csv}")


if __name__ == "__main__":
    main()
