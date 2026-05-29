# model_unet.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, drop_p=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn   = nn.GroupNorm(8, out_ch)
        self.act  = nn.ReLU(inplace=True)
        self.dp   = nn.Dropout2d(p=drop_p) if drop_p and drop_p > 0 else nn.Identity()

    def forward(self, x):
        return self.dp(self.act(self.bn(self.conv(x))))


class ChannelAttention(nn.Module):
    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(4, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1, bias=True)
        self.fc2 = nn.Conv2d(mid, ch, 1, bias=True)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx  = F.adaptive_max_pool2d(x, 1)
        avg = self.fc2(F.relu(self.fc1(avg), inplace=True))
        mx  = self.fc2(F.relu(self.fc1(mx ), inplace=True))
        w   = torch.sigmoid(avg + mx)
        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x):
        avg = torch.mean(x, 1, keepdim=True)
        mx, _ = torch.max(x, 1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], 1)))
        return x * w


class ResidualDoubleConvAttn(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, drop_p=0.1, reduction=16):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, 3, stride, 1, drop_p)
        self.ca    = ChannelAttention(out_ch, reduction=reduction)
        self.sa    = SpatialAttention(7)
        self.conv2 = ConvBNReLU(out_ch, out_ch, 3, 1, 1, drop_p)
        self.proj  = nn.Identity() if (in_ch == out_ch and stride == 1) else nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        idt = self.proj(x)
        y = self.conv1(x)
        y = self.ca(y)
        y = self.sa(y)
        y = self.conv2(y)
        return self.act(y + idt)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p=0.1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv1 = ConvBNReLU(in_ch, out_ch, drop_p=drop_p)
        self.conv2 = ConvBNReLU(out_ch, out_ch, drop_p=drop_p)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv2(self.conv1(x))
        return x


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p=0.1):
        super().__init__()
        # self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, 2)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
        )

        self.conv1 = ConvBNReLU(out_ch * 2, out_ch, drop_p=drop_p)
        self.conv2 = ConvBNReLU(out_ch, out_ch, drop_p=drop_p)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], 1)
        return self.conv2(self.conv1(x))


class UNetRDCB_DS(nn.Module):
    def __init__(self, in_ch=5, out_ch=1, base=32, num_scales=4,
                 use_rdcb_stem=True, use_rdcb_bottleneck=True, use_hybrid_attn=True,
                 drop_p=0.1, reduction=16):
        super().__init__()
        assert num_scales >= 3

        C = [base, base * 2, base * 4, base * 8, base * 16]

        # Stem
        self.stem = ResidualDoubleConvAttn(in_ch, C[0], stride=1, drop_p=drop_p, reduction=reduction)

        self.enc2 = DownBlock(C[0], C[1], drop_p)
        self.enc3 = DownBlock(C[1], C[2], drop_p) if num_scales >= 3 else None
        self.enc4 = DownBlock(C[2], C[3], drop_p) if num_scales >= 4 else None

        bott_in  = C[3] if num_scales >= 4 else C[2]
        bott_out = C[4 if num_scales >= 4 else 3]
        self.bott = ResidualDoubleConvAttn(bott_in, bott_out, stride=2, drop_p=drop_p, reduction=reduction)

        if num_scales >= 4:
            self.dec4 = UpBlock(bott_out, C[3], drop_p)
            self.dec3 = UpBlock(C[3],     C[2], drop_p)
            self.dec2 = UpBlock(C[2],     C[1], drop_p)
            self.dec1 = UpBlock(C[1],     C[0], drop_p)
        else:
            self.dec3 = UpBlock(bott_out, C[2], drop_p)
            self.dec2 = UpBlock(C[2],     C[1], drop_p)
            self.dec1 = UpBlock(C[1],     C[0], drop_p)

        # 深度监督 heads（保持你原命名与输出）
        # out_ch=1: 总云量单通道；out_ch=3: 高/中/低三通道
        self.out_ch = int(out_ch)
        self.side_deep = nn.Conv2d(C[3], self.out_ch, 1)
        self.side_middle = nn.Conv2d(C[2], self.out_ch, 1)
        self.side_shallow = nn.Conv2d(C[1], self.out_ch, 1)
        self.head_main = nn.Conv2d(C[0], self.out_ch, 1)

        self.enc4_exists = (self.enc4 is not None)

    def forward(self, x):
        H0, W0 = x.shape[-2:]

        s1 = self.stem(x)              # ×2
        s2 = self.enc2(s1)             # ×4
        s3 = self.enc3(s2)             # ×8
        s4 = self.enc4(s3) if self.enc4_exists else None  # ×16

        b_in = s4 if self.enc4_exists else s3
        b = self.bott(b_in)

        if self.enc4_exists:
            d4 = self.dec4(b, s4)
            d3 = self.dec3(d4, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)
            y_deep = F.interpolate(self.side_deep(d4), (H0, W0), mode='bilinear', align_corners=False)
        else:
            d3 = self.dec3(b, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)
            y_deep = F.interpolate(self.side_middle(d3), (H0, W0), mode='bilinear', align_corners=False)

        y_mid  = F.interpolate(self.side_middle(d3),  (H0, W0), mode='bilinear', align_corners=False)
        y_sh   = F.interpolate(self.side_shallow(d2), (H0, W0), mode='bilinear', align_corners=False)
        y_main = F.interpolate(self.head_main(d1),    (H0, W0), mode='bilinear', align_corners=False)

        return [y_main, y_deep, y_mid, y_sh]
