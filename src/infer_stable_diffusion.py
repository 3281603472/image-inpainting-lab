import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def list_damaged_images(folder: Path) -> list[Path]:
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS])


def find_mask(mask_dir: Path, damaged_path: Path) -> Path:
    name = damaged_path.name
    if "_damaged" in name:
        mask_name = name.replace("_damaged", "_mask")
        p = mask_dir / mask_name
        if p.exists():
            return p

    stem = damaged_path.stem
    candidates = [
        mask_dir / f"{stem}_mask.png",
        mask_dir / f"{stem}.png",
        mask_dir / damaged_path.name,
    ]
    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(f"Cannot find mask for {damaged_path.name} in {mask_dir}")


def resize_to_multiple_of_8(img: Image.Image, size: int | None = None) -> Image.Image:
    if size is not None:
        return img.resize((size, size), Image.BICUBIC)
    w, h = img.size
    w = w - w % 8
    h = h - h % 8
    return img.resize((w, h), Image.BICUBIC)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--damaged_dir", default="data/processed/test/damaged")
    parser.add_argument("--mask_dir", default="data/processed/test/mask")
    parser.add_argument("--output_dir", default="outputs/stable_diffusion/test")
    parser.add_argument("--model_id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--prompt", default="restore the damaged region, natural texture, consistent style, no new objects")
    parser.add_argument("--negative_prompt", default="watermark, text, logo, extra objects, distorted structure, modern object")
    parser.add_argument("--image_size", default=512, type=int)
    parser.add_argument("--steps", default=30, type=int)
    parser.add_argument("--guidance_scale", default=7.5, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    try:
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as e:
        raise ImportError("Please install diffusers transformers accelerate safetensors.") from e

    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    damaged_paths = list_damaged_images(Path(args.damaged_dir))
    generator = torch.Generator(device=device).manual_seed(args.seed)

    for damaged_path in tqdm(damaged_paths, desc="Stable Diffusion Inpainting"):
        mask_path = find_mask(Path(args.mask_dir), damaged_path)

        image = Image.open(damaged_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        image = resize_to_multiple_of_8(image, args.image_size)
        mask = mask.resize(image.size, Image.NEAREST)

        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            image=image,
            mask_image=mask,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images[0]

        if "_damaged" in damaged_path.name:
            stem = damaged_path.name.replace("_damaged", "").rsplit(".", 1)[0]
        else:
            stem = damaged_path.stem

        result.save(out_dir / f"{stem}_sd.png")

    print(f"Saved Stable Diffusion results to: {out_dir}")


if __name__ == "__main__":
    main()
