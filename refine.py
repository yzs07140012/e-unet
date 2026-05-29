# refine.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F


# ================== 细节保留：Fast Guided Filter + 多尺度注入 ==================
def _box_blur_t(x_t: torch.Tensor, k: int) -> torch.Tensor:
    pad = k // 2
    w = torch.ones((1, 1, k, k), dtype=x_t.dtype, device=x_t.device) / float(k * k)
    return F.conv2d(F.pad(x_t, (pad, pad, pad, pad), mode='replicate'), w)


@torch.no_grad()
def fast_guided_filter(guide_np: np.ndarray, src_np: np.ndarray,
                       r: int = 8, eps: float = 1e-3,
                       device: str = 'cpu') -> np.ndarray:
    g = torch.from_numpy(guide_np[None, None, ...]).to(device=device, dtype=torch.float32)
    p = torch.from_numpy(src_np[None, None, ...]).to(device=device, dtype=torch.float32)
    k = 2 * r + 1

    mean_g = _box_blur_t(g, k)
    mean_p = _box_blur_t(p, k)
    mean_gp = _box_blur_t(g * p, k)
    cov_gp = mean_gp - mean_g * mean_p

    mean_gg = _box_blur_t(g * g, k)
    var_g = torch.clamp(mean_gg - mean_g * mean_g, min=0.0)

    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g

    mean_a = _box_blur_t(a, k)
    mean_b = _box_blur_t(b, k)
    q = mean_a * g + mean_b
    return q.squeeze().clamp(0, 1).cpu().numpy().astype(np.float32)


def _sobel_abs_np(x: np.ndarray, device='cpu') -> np.ndarray:
    t = torch.from_numpy(x[None, None, ...]).to(device=device, dtype=torch.float32)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                      dtype=torch.float32, device=device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                      dtype=torch.float32, device=device).view(1, 1, 3, 3)
    with torch.no_grad():
        gx = F.conv2d(t, kx, padding=1)
        gy = F.conv2d(t, ky, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy)
    m = mag.squeeze().cpu().numpy().astype(np.float32)
    if m.max() > 0:
        m /= (m.max() + 1e-6)
    return m


def _box_mean_np(x: np.ndarray, k: int, device='cpu') -> np.ndarray:
    t = torch.from_numpy(x[None, None, ...]).to(device=device, dtype=torch.float32)
    y = _box_blur_t(t, k)
    return y.squeeze().cpu().numpy().astype(np.float32)


def _multi_scale_blur_np(x: np.ndarray, ks: list[int], device='cpu') -> list[np.ndarray]:
    return [_box_mean_np(x, k, device=device) for k in ks]


def build_guidance_from_era(Eh: np.ndarray, Em: np.ndarray, El: np.ndarray,
                            guide_mode: str = 'maxgrad', device: str = 'cpu') -> np.ndarray:
    """按 refine_detail_guided 内部逻辑构造导向图 G"""
    if guide_mode == 'avg':
        G = (0.4 * Em + 0.35 * Eh + 0.25 * El).astype(np.float32)
    elif guide_mode == 'max':
        G = np.maximum.reduce([Eh, Em, El]).astype(np.float32)
    else:
        gh = _sobel_abs_np(Eh, device=device)
        gm = _sobel_abs_np(Em, device=device)
        gl = _sobel_abs_np(El, device=device)
        idx = np.argmax(np.stack([gh, gm, gl], axis=0), axis=0)
        G = np.take_along_axis(np.stack([Eh, Em, El], axis=0),
                               idx[None, ...], axis=0).squeeze(0).astype(np.float32)

    return np.clip(G, 0.0, 1.0).astype(np.float32)


def guided_only(pred: np.ndarray, Eh: np.ndarray, Em: np.ndarray, El: np.ndarray,
                guide_mode: str = "maxgrad", gf_radius: int = 8, gf_eps: float = 1e-3,
                device: str = 'cpu') -> np.ndarray:
    """只做导向滤波（用于定位 guided 的影响）"""
    G = build_guidance_from_era(Eh, Em, El, guide_mode=guide_mode, device=device)
    # 用位置参数，避免 fast_guided_filter 不接受 radius 关键字
    out = fast_guided_filter(G, pred, gf_radius, gf_eps)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def refine_detail_guided(pred_np: np.ndarray, Eh: np.ndarray, Em: np.ndarray, El: np.ndarray,
                         *, device='cpu',
                         guide_mode='maxgrad',            # 'avg' | 'max' | 'maxgrad'
                         gf_radius=6, gf_eps=1e-3,        # 导向滤波半径/正则
                         scales=(5, 11, 21),              # 多尺度盒滤波核
                         alpha_detail=(0.28, 0.20, 0.14),  # 各尺度细节注入系数
                         edge_boost=0.75,                 # 越小越强调边缘(0.6~0.9)
                         protect_smooth=True) -> np.ndarray:

    # 1) 构造导向图
    if guide_mode == 'avg':
        G = (0.4 * Em + 0.35 * Eh + 0.25 * El).astype(np.float32)
    elif guide_mode == 'max':
        G = np.maximum.reduce([Eh, Em, El]).astype(np.float32)
    else:
        gh = _sobel_abs_np(Eh, device=device)
        gm = _sobel_abs_np(Em, device=device)
        gl = _sobel_abs_np(El, device=device)
        idx = np.argmax(np.stack([gh, gm, gl], axis=0), axis=0)
        G = np.take_along_axis(np.stack([Eh, Em, El], axis=0), idx[None, ...], axis=0)\
              .squeeze(0).astype(np.float32)

    # 2) 导向滤波：结构对齐
    q = fast_guided_filter(G, pred_np, r=gf_radius, eps=gf_eps, device=device)

    # 3) 多尺度细节（预测细节为主、导向细节为辅）
    blurs_p = _multi_scale_blur_np(pred_np, list(scales), device=device)
    blurs_g = _multi_scale_blur_np(G,       list(scales), device=device)
    details = []
    for bp, bg, a in zip(blurs_p, blurs_g, alpha_detail):
        dp = pred_np - bp
        dg = G       - bg
        details.append(a * (0.6 * dp + 0.4 * dg))

    # 4) 边缘自适应增益
    edge = _sobel_abs_np(G, device=device)  # 0..1
    gain = np.power(np.clip(edge, 0.0, 1.0) + 1e-6, 1.0 - edge_boost)

    if protect_smooth:
        var_p = np.maximum(
            _box_mean_np(pred_np * pred_np, 9, device=device) -
            _box_mean_np(pred_np, 9, device=device) ** 2,
            0.0
        )
        gain *= (0.5 + 0.5 * (var_p / (var_p.max() + 1e-6)))

    refined = q.copy()
    for d in details:
        refined += gain * d

    # 保序回调：匹配原预测的局部均值
    mean_ref = _box_mean_np(refined, 9, device=device)
    mean_pred = _box_mean_np(pred_np, 9, device=device)
    refined = (refined - mean_ref + mean_pred).astype(np.float32)

    return np.clip(refined, 0.0, 1.0).astype(np.float32)
