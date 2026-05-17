"""
infer_real_compare.py

Run three methods on a real damaged image without clean GT:
1. U-Net
2. Partial Convolution U-Net
3. Stable Diffusion Inpainting

Mask convention: white = repair, black = keep.
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

_THIS_DIR = Path(__file__).resolve().parent
sys.path.append(str(_THIS_DIR))

from unet import build_unet
from partial_conv_unet import build_partial_conv_unet


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path):
    mask = np.array(Image.open(path).convert("L"))
    return (mask > 127).astype(np.uint8) * 255


def save_rgb(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def save_mask(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def pad_to_multiple(image, mask, multiple=16):
    h, w = image.shape[:2]
    new_h = math.ceil(h / multiple) * multiple
    new_w = math.ceil(w / multiple) * multiple
    pad_h = new_h - h
    pad_w = new_w - w

    image_pad = cv2.copyMakeBorder(
        image, 0, pad_h, 0, pad_w,
        borderType=cv2.BORDER_REPLICATE,
    )
    mask_pad = cv2.copyMakeBorder(
        mask, 0, pad_h, 0, pad_w,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    return image_pad, mask_pad, (h, w)


def crop_to_original(image, original_hw):
    h, w = original_hw
    return image[:h, :w]


def make_window_positions(length, patch_size, stride):
    if length <= patch_size:
        return [0]
    positions = list(range(0, length - patch_size + 1, stride))
    if positions[-1] != length - patch_size:
        positions.append(length - patch_size)
    return positions


def make_feather_weight(patch_size):
    y = np.hanning(patch_size)
    x = np.hanning(patch_size)
    weight = np.outer(y, x).astype(np.float32)
    weight = np.maximum(weight, 1e-3)
    return weight[..., None]


def rgb_mask_overlay(image, mask):
    overlay = image.copy().astype(np.float32)
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    m = (mask > 127)[..., None].astype(np.float32)
    overlay = overlay * (1 - 0.45 * m) + red * (0.45 * m)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def to_tensor_image(image, device):
    arr = image.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def to_tensor_mask(mask, device):
    arr = (mask.astype(np.float32) / 255.0)
    arr = (arr > 0.5).astype(np.float32)
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)


def tensor_to_rgb(t):
    arr = t.detach().cpu().clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return (arr * 255).round().astype(np.uint8)


@torch.no_grad()
def cnn_sliding_window_infer(model, image, mask, device, patch_size=512, stride=256, desc="CNN", skip_empty_mask=True):
    h, w = image.shape[:2]
    ys = make_window_positions(h, patch_size, stride)
    xs = make_window_positions(w, patch_size, stride)
    weight = make_feather_weight(patch_size)

    acc = np.zeros((h, w, 3), dtype=np.float32)
    weight_acc = np.zeros((h, w, 1), dtype=np.float32)

    model.eval()

    for y in tqdm(ys, desc=f"{desc}: rows"):
        for x in xs:
            patch_img = image[y:y + patch_size, x:x + patch_size]
            patch_mask = mask[y:y + patch_size, x:x + patch_size]

            if skip_empty_mask and patch_mask.max() == 0:
                pred_patch = patch_img.copy()
            else:
                img_t = to_tensor_image(patch_img, device)
                mask_t = to_tensor_mask(patch_mask, device)
                inp = torch.cat([img_t, mask_t], dim=1)

                pred = model(inp)
                result = pred * mask_t + img_t * (1.0 - mask_t)
                pred_patch = tensor_to_rgb(result)

            acc[y:y + patch_size, x:x + patch_size] += pred_patch.astype(np.float32) * weight
            weight_acc[y:y + patch_size, x:x + patch_size] += weight

    out = acc / np.maximum(weight_acc, 1e-6)
    return np.clip(out, 0, 255).astype(np.uint8)


def load_unet_checkpoint(checkpoint_path, device, base=64):
    model = build_unet(base=base).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def load_partial_conv_checkpoint(checkpoint_path, device, base=32):
    model = build_partial_conv_unet(base=base).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def make_pil_from_np(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_mask_pil_from_np(mask):
    return Image.fromarray(np.clip(mask, 0, 255).astype(np.uint8)).convert("L")


def windows_covering_mask(mask, patch_size=512, stride=384, min_mask_pixels=8):
    h, w = mask.shape[:2]
    ys = make_window_positions(h, patch_size, stride)
    xs = make_window_positions(w, patch_size, stride)

    windows = []
    for y in ys:
        for x in xs:
            patch_mask = mask[y:y + patch_size, x:x + patch_size]
            if int((patch_mask > 127).sum()) >= min_mask_pixels:
                windows.append((x, y))
    return windows


def gaussian_alpha(mask, blur=21):
    alpha = (mask > 127).astype(np.float32)
    if blur > 0:
        if blur % 2 == 0:
            blur += 1
        alpha = cv2.GaussianBlur(alpha, (blur, blur), 0)
    return np.clip(alpha, 0, 1)[..., None]


def sd_tiled_infer(image, mask, output_path, model_id, prompt, negative_prompt, device,
                   patch_size=512, stride=384, steps=30, guidance_scale=7.5,
                   seed=42, max_windows=-1):
    try:
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as e:
        raise ImportError("Please install diffusers transformers accelerate safetensors.") from e

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    windows = windows_covering_mask(mask, patch_size=patch_size, stride=stride)
    if max_windows > 0:
        windows = windows[:max_windows]

    if not windows:
        print("[StableDiffusion] mask is empty. Return original image.")
        return image.copy()

    result = image.copy().astype(np.float32)
    generator = torch.Generator(device=device).manual_seed(seed)

    for idx, (x, y) in enumerate(tqdm(windows, desc="Stable Diffusion tiled")):
        patch_img = image[y:y + patch_size, x:x + patch_size]
        patch_mask = mask[y:y + patch_size, x:x + patch_size]
        if patch_img.shape[0] != patch_size or patch_img.shape[1] != patch_size:
            continue

        pil_img = make_pil_from_np(patch_img)
        pil_mask = make_mask_pil_from_np(patch_mask)

        out = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=pil_img,
            mask_image=pil_mask,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]

        out_np = np.array(out).astype(np.float32)
        alpha = gaussian_alpha(patch_mask, blur=25)

        old = result[y:y + patch_size, x:x + patch_size]
        result[y:y + patch_size, x:x + patch_size] = old * (1 - alpha) + out_np * alpha

        if idx == 0 or (idx + 1) % 5 == 0:
            save_rgb(output_path.with_name(output_path.stem + f"_intermediate_{idx+1:03d}.png"), result)

    return np.clip(result, 0, 255).astype(np.uint8)


def resize_keep_aspect(img, target_h):
    h, w = img.shape[:2]
    scale = target_h / h
    new_w = int(round(w * scale))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def add_title_np(img, title, title_h=46):
    pil = Image.fromarray(img.astype(np.uint8)).convert("RGB")
    w, h = pil.size
    canvas = Image.new("RGB", (w, h + title_h), (255, 255, 255))
    canvas.paste(pil, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 14), title, fill=(0, 0, 0))
    return np.array(canvas)


def concat_panels(panels, titles, target_h=900):
    resized = [resize_keep_aspect(p, target_h) for p in panels]
    titled = [add_title_np(p, t) for p, t in zip(resized, titles)]
    h = max(p.shape[0] for p in titled)
    total_w = sum(p.shape[1] for p in titled)
    canvas = np.ones((h, total_w, 3), dtype=np.uint8) * 255

    x = 0
    for p in titled:
        canvas[:p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1]
    return canvas


def make_whole_comparison(damaged, mask, unet, pconv, sd, out_path, target_h=900):
    mask_overlay = rgb_mask_overlay(damaged, mask)
    comp = concat_panels(
        [damaged, mask_overlay, unet, pconv, sd],
        ["Damaged", "Mask Overlay", "U-Net", "PartialConv", "Stable Diffusion"],
        target_h=target_h,
    )
    save_rgb(out_path, comp)


def make_zoom_bboxes(mask, crop_size=512, max_crops=4):
    bin_mask = (mask > 127).astype(np.uint8)
    num, labels, stats, centers = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    comps = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 10:
            continue
        cx, cy = centers[i]
        comps.append((area, int(cx), int(cy)))

    comps.sort(reverse=True)
    h, w = mask.shape[:2]
    bboxes = []
    used = []

    for _, cx, cy in comps:
        half = crop_size // 2
        x1 = int(np.clip(cx - half, 0, max(0, w - crop_size)))
        y1 = int(np.clip(cy - half, 0, max(0, h - crop_size)))
        x2 = min(w, x1 + crop_size)
        y2 = min(h, y1 + crop_size)

        duplicate = False
        for ux1, uy1, ux2, uy2 in used:
            ix1, iy1 = max(x1, ux1), max(y1, uy1)
            ix2, iy2 = min(x2, ux2), min(y2, uy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area = (x2 - x1) * (y2 - y1)
            if inter / max(1, area) > 0.5:
                duplicate = True
                break

        if not duplicate:
            bboxes.append((x1, y1, x2, y2))
            used.append((x1, y1, x2, y2))

        if len(bboxes) >= max_crops:
            break

    return bboxes


def crop(image, bbox):
    x1, y1, x2, y2 = bbox
    return image[y1:y2, x1:x2]


def make_zoom_comparisons(damaged, mask, unet, pconv, sd, out_dir, crop_size=512, max_crops=4):
    out_dir.mkdir(parents=True, exist_ok=True)
    bboxes = make_zoom_bboxes(mask, crop_size=crop_size, max_crops=max_crops)

    for idx, bbox in enumerate(bboxes, start=1):
        dm = crop(damaged, bbox)
        mk = crop(mask, bbox)
        u = crop(unet, bbox)
        p = crop(pconv, bbox)
        s = crop(sd, bbox)
        overlay = rgb_mask_overlay(dm, mk)

        comp = concat_panels(
            [dm, overlay, u, p, s],
            ["Damaged", "Mask Overlay", "U-Net", "PartialConv", "Stable Diffusion"],
            target_h=min(512, dm.shape[0]),
        )
        save_rgb(out_dir / f"zoom_{idx:02d}.png", comp)


def main():
    parser = argparse.ArgumentParser(description="Real image inpainting comparison.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output_dir", default="outputs/course_test_compare")

    parser.add_argument("--unet_ckpt", default="checkpoints/unet/best.pth")
    parser.add_argument("--partial_ckpt", default="checkpoints/partial_conv/best.pth")
    parser.add_argument("--unet_base", default=64, type=int)
    parser.add_argument("--partial_base", default=32, type=int)

    parser.add_argument("--patch_size", default=512, type=int)
    parser.add_argument("--stride", default=256, type=int)
    parser.add_argument("--multiple", default=16, type=int)

    parser.add_argument("--run_sd", action="store_true")
    parser.add_argument("--sd_model_id", default="runwayml/stable-diffusion-inpainting")
    parser.add_argument("--sd_patch_size", default=512, type=int)
    parser.add_argument("--sd_stride", default=384, type=int)
    parser.add_argument("--sd_steps", default=30, type=int)
    parser.add_argument("--sd_guidance", default=7.5, type=float)
    parser.add_argument("--sd_seed", default=42, type=int)
    parser.add_argument("--sd_max_windows", default=-1, type=int)

    parser.add_argument(
        "--prompt",
        default="restore the damaged fold regions of an ancient Chinese painting, preserve the original painting style, preserve the figure and plum blossom branches, natural paper texture, no new objects",
    )
    parser.add_argument(
        "--negative_prompt",
        default="modern object, extra face, extra hand, extra branch, text, watermark, photorealistic, distorted anatomy, over-smoothing",
    )

    parser.add_argument("--comparison_height", default=900, type=int)
    parser.add_argument("--zoom_crop_size", default=512, type=int)
    parser.add_argument("--max_zoom_crops", default=4, type=int)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}")

    image = load_rgb(args.image)
    mask = load_mask(args.mask)

    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image and mask shape mismatch: image={image.shape[:2]}, mask={mask.shape[:2]}")

    print(f"Original size: W={image.shape[1]}, H={image.shape[0]}")
    image_pad, mask_pad, original_hw = pad_to_multiple(image, mask, multiple=args.multiple)
    print(f"Padded size: W={image_pad.shape[1]}, H={image_pad.shape[0]}")

    save_rgb(out_dir / "00_damaged_original.png", image)
    save_mask(out_dir / "01_mask.png", mask)
    save_rgb(out_dir / "02_mask_overlay.png", rgb_mask_overlay(image, mask))

    print("\n[1/3] Running U-Net...")
    unet = load_unet_checkpoint(args.unet_ckpt, device=device, base=args.unet_base)
    unet_result_pad = cnn_sliding_window_infer(
        unet, image_pad, mask_pad, device=device,
        patch_size=args.patch_size, stride=args.stride,
        desc="U-Net",
        skip_empty_mask=True,
    )
    unet_result = crop_to_original(unet_result_pad, original_hw)
    save_rgb(out_dir / "result_unet.png", unet_result)

    print("\n[2/3] Running PartialConv U-Net...")
    pconv = load_partial_conv_checkpoint(args.partial_ckpt, device=device, base=args.partial_base)
    pconv_result_pad = cnn_sliding_window_infer(
        pconv, image_pad, mask_pad, device=device,
        patch_size=args.patch_size, stride=args.stride,
        desc="PartialConv",
        skip_empty_mask=True,
    )
    pconv_result = crop_to_original(pconv_result_pad, original_hw)
    save_rgb(out_dir / "result_partial_conv.png", pconv_result)

    print("\n[3/3] Stable Diffusion...")
    sd_out_path = out_dir / "result_stable_diffusion.png"
    if args.run_sd:
        sd_result_pad = sd_tiled_infer(
            image=image_pad,
            mask=mask_pad,
            output_path=sd_out_path,
            model_id=args.sd_model_id,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            device=device,
            patch_size=args.sd_patch_size,
            stride=args.sd_stride,
            steps=args.sd_steps,
            guidance_scale=args.sd_guidance,
            seed=args.sd_seed,
            max_windows=args.sd_max_windows,
        )
        sd_result = crop_to_original(sd_result_pad, original_hw)
        save_rgb(sd_out_path, sd_result)
    else:
        print("Skipped Stable Diffusion. Use --run_sd to enable it.")
        if sd_out_path.exists():
            sd_result = load_rgb(sd_out_path)
            print(f"Loaded existing Stable Diffusion result: {sd_out_path}")
        else:
            sd_result = image.copy()
            save_rgb(sd_out_path, sd_result)

    print("\nMaking comparison figures...")
    make_whole_comparison(
        damaged=image,
        mask=mask,
        unet=unet_result,
        pconv=pconv_result,
        sd=sd_result,
        out_path=out_dir / "comparison_whole.png",
        target_h=args.comparison_height,
    )

    make_zoom_comparisons(
        damaged=image,
        mask=mask,
        unet=unet_result,
        pconv=pconv_result,
        sd=sd_result,
        out_dir=out_dir / "zoom",
        crop_size=args.zoom_crop_size,
        max_crops=args.max_zoom_crops,
    )

    print("\nDone.")
    print(f"Outputs saved to: {out_dir}")
    print(f"Whole comparison: {out_dir / 'comparison_whole.png'}")
    print(f"Zoom comparisons: {out_dir / 'zoom'}")


if __name__ == "__main__":
    main()
