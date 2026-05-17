import torch
import torch.nn as nn
import torch.nn.functional as F


class PartialConv2d(nn.Module):
    """
    Minimal Partial Convolution layer.

    x:    [B, C, H, W]
    mask: [B, 1, H, W], 1 = valid, 0 = hole

    Note:
    In this project, input mask from dataset uses 1 = hole.
    Before feeding PartialConvUNet, the model internally converts it to valid_mask = 1 - hole_mask.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1, padding: int = 1, bias: bool = True):
        super().__init__()
        self.input_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.slide_winsize = kernel_size * kernel_size

        self.register_buffer("weight_mask_updater", torch.ones(1, 1, kernel_size, kernel_size))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if mask.shape[1] != 1:
            raise ValueError("mask must have one channel")

        x_masked = x * mask

        with torch.no_grad():
            mask_sum = F.conv2d(
                mask,
                self.weight_mask_updater,
                bias=None,
                stride=self.stride,
                padding=self.padding,
            )
            no_update = mask_sum == 0
            mask_ratio = self.slide_winsize / (mask_sum + 1e-8)
            mask_ratio = mask_ratio.masked_fill(no_update, 0.0)
            new_mask = torch.ones_like(mask_sum)
            new_mask = new_mask.masked_fill(no_update, 0.0)

        out = self.input_conv(x_masked)
        if self.input_conv.bias is not None:
            bias = self.input_conv.bias.view(1, -1, 1, 1)
            out = (out - bias) * mask_ratio + bias
            out = out * new_mask
        else:
            out = out * mask_ratio

        return out, new_mask


class PConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True):
        super().__init__()
        layers = [PartialConv2d(in_ch, out_ch, 3, 1, 1)]
        self.pconv = layers[0]
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, mask = self.pconv(x, mask)
        x = self.bn(x)
        x = self.act(x)
        return x, mask


class PartialConvUNet(nn.Module):
    """
    PartialConv U-Net.

    Input:
        x: [B, 4, H, W], damaged RGB + hole mask
           hole mask: 1 = region to inpaint, 0 = known region

    Output:
        restored: [B, 3, H, W], range [0, 1]
    """

    def __init__(self, base: int = 32):
        super().__init__()

        self.enc1a = PConvBlock(3, base, use_bn=False)
        self.enc1b = PConvBlock(base, base)

        self.enc2a = PConvBlock(base, base * 2)
        self.enc2b = PConvBlock(base * 2, base * 2)

        self.enc3a = PConvBlock(base * 2, base * 4)
        self.enc3b = PConvBlock(base * 4, base * 4)

        self.enc4a = PConvBlock(base * 4, base * 8)
        self.enc4b = PConvBlock(base * 8, base * 8)

        self.bottleneck_a = PConvBlock(base * 8, base * 16)
        self.bottleneck_b = PConvBlock(base * 16, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, 2)
        self.dec4 = nn.Sequential(
            nn.Conv2d(base * 16, base * 8, 3, padding=1),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 8, base * 8, 3, padding=1),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = nn.Sequential(
            nn.Conv2d(base * 8, base * 4, 3, padding=1),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 4, base * 4, 3, padding=1),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(base * 4, base * 2, 3, padding=1),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base * 2, 3, padding=1),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(base * 2, base, 3, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )

        self.out_conv = nn.Conv2d(base, 3, 1)

    def _down(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.max_pool2d(x, 2)
        mask = F.max_pool2d(mask, 2)
        return x, mask

    def _up_cat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([skip, x], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        damaged = x[:, :3]
        hole_mask = x[:, 3:4]
        valid_mask = 1.0 - hole_mask

        e1, m1 = self.enc1a(damaged, valid_mask)
        e1, m1 = self.enc1b(e1, m1)

        x2, m2 = self._down(e1, m1)
        e2, m2 = self.enc2a(x2, m2)
        e2, m2 = self.enc2b(e2, m2)

        x3, m3 = self._down(e2, m2)
        e3, m3 = self.enc3a(x3, m3)
        e3, m3 = self.enc3b(e3, m3)

        x4, m4 = self._down(e3, m3)
        e4, m4 = self.enc4a(x4, m4)
        e4, m4 = self.enc4b(e4, m4)

        xb, mb = self._down(e4, m4)
        b, mb = self.bottleneck_a(xb, mb)
        b, mb = self.bottleneck_b(b, mb)

        d4 = self.up4(b)
        d4 = self._up_cat(d4, e4)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = self._up_cat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._up_cat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._up_cat(d1, e1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.out_conv(d1))


def build_partial_conv_unet(base: int = 32) -> PartialConvUNet:
    return PartialConvUNet(base=base)
