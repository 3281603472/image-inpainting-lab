import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from dataset import InpaintingDataset
from unet import build_unet


def save_tensor_rgb(t: torch.Tensor, path: Path) -> None:
    arr = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    arr = (arr * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/test")
    parser.add_argument("--checkpoint", default="checkpoints/unet/best.pth")
    parser.add_argument("--output_dir", default="outputs/unet/test")
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--base", default=64, type=int)
    parser.add_argument("--batch_size", default=1, type=int)
    parser.add_argument("--num_workers", default=0, type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = InpaintingDataset(args.data_dir, image_size=args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_unet(base=args.base).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    for batch in tqdm(loader, desc="Infer U-Net"):
        x = batch["input"].to(device)
        damaged = batch["damaged"].to(device)
        mask = batch["mask"].to(device)
        pred = model(x)

        # Composite: keep known region from damaged, use prediction inside mask.
        result = pred * mask + damaged * (1 - mask)

        for i, stem in enumerate(batch["stem"]):
            save_tensor_rgb(result[i], out_dir / f"{stem}_unet.png")

    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
