# # model_plain_unet.py
# # -*- coding: utf-8 -*-
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
#
# class ConvBNReLU(nn.Module):
#     def __init__(self, in_ch, out_ch, k=3, s=1, p=1, drop_p=0.1):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
#         self.bn = nn.GroupNorm(8, out_ch)
#         self.act = nn.ReLU(inplace=True)
#         self.dp = nn.Dropout2d(p=drop_p) if drop_p and drop_p > 0 else nn.Identity()
#
#     def forward(self, x):
#         return self.dp(self.act(self.bn(self.conv(x))))
#
#
# class DoubleConv(nn.Module):
#     def __init__(self, in_ch, out_ch, drop_p=0.1):
#         super().__init__()
#         self.conv1 = ConvBNReLU(in_ch, out_ch, 3, 1, 1, drop_p)
#         self.conv2 = ConvBNReLU(out_ch, out_ch, 3, 1, 1, drop_p)
#
#     def forward(self, x):
#         return self.conv2(self.conv1(x))
#
#
# class DownBlock(nn.Module):
#     def __init__(self, in_ch, out_ch, drop_p=0.1):
#         super().__init__()
#         self.pool = nn.MaxPool2d(2)
#         self.conv = DoubleConv(in_ch, out_ch, drop_p=drop_p)
#
#     def forward(self, x):
#         x = self.pool(x)
#         x = self.conv(x)
#         return x
#
#
# class UpBlock(nn.Module):
#     def __init__(self, in_ch, out_ch, drop_p=0.1):
#         super().__init__()
#         self.up = nn.Sequential(
#             nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
#             nn.Conv2d(in_ch, out_ch, 1, bias=False),
#         )
#         self.conv = DoubleConv(out_ch * 2, out_ch, drop_p=drop_p)
#
#     def forward(self, x, skip):
#         x = self.up(x)
#         if x.shape[-2:] != skip.shape[-2:]:
#             x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
#         x = torch.cat([x, skip], dim=1)
#         return self.conv(x)
#
#
# class PlainUNet_DS(nn.Module):
#     """
#     标准 U-Net + 深度监督头
#     保持输出格式与现有 Trainer 完全一致：
#         return [y_main, y_deep, y_mid, y_sh]
#     """
#     def __init__(self, in_ch=3, out_ch=3, base=32, num_scales=4, drop_p=0.1, **kwargs):
#         super().__init__()
#         assert num_scales >= 3
#
#         C = [base, base * 2, base * 4, base * 8, base * 16]
#
#         self.stem = DoubleConv(in_ch, C[0], drop_p=drop_p)
#
#         self.enc2 = DownBlock(C[0], C[1], drop_p)
#         self.enc3 = DownBlock(C[1], C[2], drop_p) if num_scales >= 3 else None
#         self.enc4 = DownBlock(C[2], C[3], drop_p) if num_scales >= 4 else None
#
#         bott_in = C[3] if num_scales >= 4 else C[2]
#         bott_out = C[4 if num_scales >= 4 else 3]
#         self.bott = DownBlock(bott_in, bott_out, drop_p)
#
#         if num_scales >= 4:
#             self.dec4 = UpBlock(bott_out, C[3], drop_p)
#             self.dec3 = UpBlock(C[3], C[2], drop_p)
#             self.dec2 = UpBlock(C[2], C[1], drop_p)
#             self.dec1 = UpBlock(C[1], C[0], drop_p)
#         else:
#             self.dec3 = UpBlock(bott_out, C[2], drop_p)
#             self.dec2 = UpBlock(C[2], C[1], drop_p)
#             self.dec1 = UpBlock(C[1], C[0], drop_p)
#
#         self.out_ch = int(out_ch)
#         self.side_deep = nn.Conv2d(C[3], self.out_ch, 1)
#         self.side_middle = nn.Conv2d(C[2], self.out_ch, 1)
#         self.side_shallow = nn.Conv2d(C[1], self.out_ch, 1)
#         self.head_main = nn.Conv2d(C[0], self.out_ch, 1)
#
#         self.enc4_exists = (self.enc4 is not None)
#
#     def forward(self, x):
#         H0, W0 = x.shape[-2:]
#
#         s1 = self.stem(x)
#         s2 = self.enc2(s1)
#         s3 = self.enc3(s2)
#         s4 = self.enc4(s3) if self.enc4_exists else None
#
#         b_in = s4 if self.enc4_exists else s3
#         b = self.bott(b_in)
#
#         if self.enc4_exists:
#             d4 = self.dec4(b, s4)
#             d3 = self.dec3(d4, s3)
#             d2 = self.dec2(d3, s2)
#             d1 = self.dec1(d2, s1)
#             y_deep = F.interpolate(self.side_deep(d4), (H0, W0), mode='bilinear', align_corners=False)
#         else:
#             d3 = self.dec3(b, s3)
#             d2 = self.dec2(d3, s2)
#             d1 = self.dec1(d2, s1)
#             y_deep = F.interpolate(self.side_middle(d3), (H0, W0), mode='bilinear', align_corners=False)
#
#         y_mid = F.interpolate(self.side_middle(d3), (H0, W0), mode='bilinear', align_corners=False)
#         y_sh = F.interpolate(self.side_shallow(d2), (H0, W0), mode='bilinear', align_corners=False)
#         y_main = F.interpolate(self.head_main(d1), (H0, W0), mode='bilinear', align_corners=False)
#
#         return [y_main, y_deep, y_mid, y_sh]

# model_plain_unet.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, drop_p=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.GroupNorm(8, out_ch)
        self.act = nn.ReLU(inplace=True)
        self.dp = nn.Dropout2d(p=drop_p) if drop_p and drop_p > 0 else nn.Identity()

    def forward(self, x):
        return self.dp(self.act(self.bn(self.conv(x))))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p=0.1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, 3, 1, 1, drop_p)
        self.conv2 = ConvBNReLU(out_ch, out_ch, 3, 1, 1, drop_p)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p=0.1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, drop_p=drop_p)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop_p=0.1):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
        )
        self.conv = DoubleConv(out_ch * 2, out_ch, drop_p=drop_p)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class PlainUNet(nn.Module):
    """
    真正的 plain U-Net（无残差、无注意力、无深度监督）

    为兼容现有 TrainerResidual._multi_output_loss：
        - forward 仍返回 list，但只包含一个主输出 [y_main]
        - 这样 trainer 不需要修改，ds_weights 中其余分支会自然失效
    """
    def __init__(self, in_ch=3, out_ch=3, base=32, num_scales=4, drop_p=0.1, **kwargs):
        super().__init__()
        assert num_scales >= 3

        C = [base, base * 2, base * 4, base * 8, base * 16]

        self.stem = DoubleConv(in_ch, C[0], drop_p=drop_p)

        self.enc2 = DownBlock(C[0], C[1], drop_p)
        self.enc3 = DownBlock(C[1], C[2], drop_p) if num_scales >= 3 else None
        self.enc4 = DownBlock(C[2], C[3], drop_p) if num_scales >= 4 else None

        bott_in = C[3] if num_scales >= 4 else C[2]
        bott_out = C[4 if num_scales >= 4 else 3]
        self.bott = DownBlock(bott_in, bott_out, drop_p)

        if num_scales >= 4:
            self.dec4 = UpBlock(bott_out, C[3], drop_p)
            self.dec3 = UpBlock(C[3], C[2], drop_p)
            self.dec2 = UpBlock(C[2], C[1], drop_p)
            self.dec1 = UpBlock(C[1], C[0], drop_p)
        else:
            self.dec3 = UpBlock(bott_out, C[2], drop_p)
            self.dec2 = UpBlock(C[2], C[1], drop_p)
            self.dec1 = UpBlock(C[1], C[0], drop_p)

        self.out_ch = int(out_ch)
        self.head_main = nn.Conv2d(C[0], self.out_ch, 1)
        self.enc4_exists = (self.enc4 is not None)

    def forward(self, x):
        H0, W0 = x.shape[-2:]

        s1 = self.stem(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3) if self.enc4_exists else None

        b_in = s4 if self.enc4_exists else s3
        b = self.bott(b_in)

        if self.enc4_exists:
            d4 = self.dec4(b, s4)
            d3 = self.dec3(d4, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)
        else:
            d3 = self.dec3(b, s3)
            d2 = self.dec2(d3, s2)
            d1 = self.dec1(d2, s1)

        y_main = F.interpolate(self.head_main(d1), (H0, W0), mode='bilinear', align_corners=False)

        # 返回单元素 list，兼容现有 trainer 的 multi-output 接口
        return [y_main]


# 兼容旧命名，避免外部 import 报错
PlainUNet_NoDS = PlainUNet
