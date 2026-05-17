# Image Inpainting Lab Minimal

Methods:
1. U-Net
2. Partial Convolution U-Net
3. Stable Diffusion Inpainting

Dataset format after preprocessing:

```text
data/processed/
├── course_test/
│   ├── damaged/
│   └── mask/
├── train/
│   ├── clean/
│   ├── damaged/
│   └── mask/
├── val/
│   ├── clean/
│   ├── damaged/
│   └── mask/
└── test/
    ├── clean/
    ├── damaged/
    └── mask/
```

## 1. Preprocess DIV2K

```bash
python src/preprocess_div2k.py ^
  --train_dir data/raw/div2k/DIV2K_train_HR ^
  --val_dir data/raw/div2k/DIV2K_valid_HR ^
  --output_dir data/processed ^
  --patch_size 256 ^
  --max_train_images 200 ^
  --max_val_images 50 ^
  --max_test_images 50 ^
  --train_patches_per_image 5
```

## 2. Train U-Net

```bash
python src/train_unet.py --data_dir data/processed --epochs 20 --batch_size 8 --image_size 256
```

## 3. Train Partial Convolution U-Net

```bash
python src/train_partial_conv.py --data_dir data/processed --epochs 20 --batch_size 8 --image_size 256
```

## 4. Inference

```bash
python src/infer_unet.py --data_dir data/processed/test --checkpoint checkpoints/unet/best.pth --output_dir outputs/unet/test
python src/infer_partial_conv.py --data_dir data/processed/test --checkpoint checkpoints/partial_conv/best.pth --output_dir outputs/partial_conv/test
```

## 5. Stable Diffusion Inpainting

```bash
python src/infer_stable_diffusion.py ^
  --damaged_dir data/processed/test/damaged ^
  --mask_dir data/processed/test/mask ^
  --output_dir outputs/stable_diffusion/test ^
  --model_id runwayml/stable-diffusion-inpainting
```

## 6. Evaluate

```bash
python src/evaluate.py --clean_dir data/processed/test/clean --pred_dir outputs/unet/test --output_csv outputs/unet_metrics.csv
python src/evaluate.py --clean_dir data/processed/test/clean --pred_dir outputs/partial_conv/test --output_csv outputs/partial_conv_metrics.csv
```

## 7. Visualize

```bash
python src/visualize.py ^
  --clean_dir data/processed/test/clean ^
  --damaged_dir data/processed/test/damaged ^
  --mask_dir data/processed/test/mask ^
  --pred_dirs outputs/unet/test outputs/partial_conv/test outputs/stable_diffusion/test ^
  --method_names UNet PartialConv StableDiffusion ^
  --output_dir outputs/comparisons/test
```

## 8. course_test

```bash
python src/infer_real_compare.py --image data/processed/course_test/damaged/img_inpainting.jpg --mask data/processed/course_test/mask/img_inpainting_mask.png --unet_ckpt checkpoints/unet/best.pth --partial_ckpt checkpoints/partial_conv/best.pth --output_dir outputs/course_test_compare --patch_size 512 --stride 256 --run_sd --sd_patch_size 512 --sd_stride 384 --sd_steps 30 --sd_guidance 7.5
```
### result
![Comparison Result](assets/comparison_whole.png)