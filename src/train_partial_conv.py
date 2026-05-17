import argparse
import csv
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
from dataset import InpaintingDataset
from partial_conv_unet import build_partial_conv_unet


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def inpaint_l1_loss(pred: torch.Tensor, clean: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    hole_loss = F.l1_loss(pred * mask, clean * mask)
    valid_loss = F.l1_loss(pred * (1 - mask), clean * (1 - mask))
    return hole_loss + 0.1 * valid_loss


@torch.no_grad()
def validate(model, loader, device) -> float:
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        x = batch["input"].to(device)
        clean = batch["clean"].to(device)
        mask = batch["mask"].to(device)
        pred = model(x)
        loss = inpaint_l1_loss(pred, clean, mask)
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(1, n)


def train(args) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    train_set = InpaintingDataset(Path(args.data_dir) / "train", image_size=args.image_size)
    val_set = InpaintingDataset(Path(args.data_dir) / "val", image_size=args.image_size)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = build_partial_conv_unet(base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    log_path = save_dir / "train_log.csv"
    best_val = float("inf")

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            n = 0

            pbar = tqdm(train_loader, desc=f"PartialConv epoch {epoch}/{args.epochs}")
            for batch in pbar:
                x = batch["input"].to(device)
                clean = batch["clean"].to(device)
                mask = batch["mask"].to(device)

                pred = model(x)
                loss = inpaint_l1_loss(pred, clean, mask)

                opt.zero_grad()
                loss.backward()
                opt.step()

                total += loss.item() * x.size(0)
                n += x.size(0)
                pbar.set_postfix(loss=loss.item())

            train_loss = total / max(1, n)
            val_loss = validate(model, val_loader, device)

            writer.writerow({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            f.flush()

            ckpt = {
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": val_loss,
                "args": vars(args),
            }
            torch.save(ckpt, save_dir / "last.pth")

            if val_loss < best_val:
                best_val = val_loss
                torch.save(ckpt, save_dir / "best.pth")

            print(f"epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} best={best_val:.6f}")

    print(f"Training finished. Best checkpoint: {save_dir / 'best.pth'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--save_dir", default="checkpoints/partial_conv")
    parser.add_argument("--image_size", default=256, type=int)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch_size", default=8, type=int)
    parser.add_argument("--base", default=32, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--weight_decay", default=1e-4, type=float)
    parser.add_argument("--num_workers", default=2, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
