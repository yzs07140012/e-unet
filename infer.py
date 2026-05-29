# infer.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os, glob, math
from typing import Tuple
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from tqdm import tqdm
from contextlib import nullcontext

from losses import residual_to_final
from refine import refine_detail_guided, fast_guided_filter, build_guidance_from_era

DEFAULT_OLS_WEIGHTS = (0.28828538, 0.29783626, 0.35323826)
NODATA_VAL = -9999.0

# AMP compatibility
try:
    from torch.cuda.amp import autocast as cuda_autocast
    _HAS_CUDA_AMP = True
except Exception:
    cuda_autocast = None
    _HAS_CUDA_AMP = False


def autocast_ctx(device: torch.device):
    if device.type == 'cuda' and _HAS_CUDA_AMP:
        return cuda_autocast()
    return nullcontext()


def safe_read_tif(path: str) -> Tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile
        nodata = profile.get("nodata", None)
        if nodata is not None:
            arr = np.where(arr == nodata, np.nan, arr)
        arr = np.where(arr <= -1e4, np.nan, arr)
    return arr, profile


def write_tif_like(ref_profile: dict, save_path: str, array2d: np.ndarray):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    profile = ref_profile.copy()
    profile.update({
        "count": 1, "dtype": "float32", "nodata": NODATA_VAL,
        "compress": "deflate", "predictor": 2,
        "tiled": True, "blockxsize": 256, "blockysize": 256,
    })
    data = array2d.astype(np.float32)
    data = np.where(np.isfinite(data), data, NODATA_VAL).astype(np.float32)
    with rasterio.open(save_path, "w", **profile) as dst:
        dst.write(data, 1)


def assert_same_grid(prof_a: dict, prof_b: dict, name_a="A", name_b="B"):
    for k in ["crs", "transform", "width", "height"]:
        if prof_a.get(k) != prof_b.get(k):
            raise AssertionError(f"网格不一致: {name_a}.{k}!={name_b}.{k}")


def _box_mean_np_local(img: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return img.astype(np.float32)
    if k % 2 == 0:
        k += 1
    r = k // 2
    x = img.astype(np.float32)
    H, W = x.shape
    xp = np.pad(x, ((r, r), (r, r)), mode='edge')
    Hp, Wp = xp.shape
    ii = np.zeros((Hp + 1, Wp + 1), dtype=np.float32)
    ii[1:, 1:] = np.cumsum(np.cumsum(xp, axis=0), axis=1)
    s = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
    return s / float(k * k)


@torch.no_grad()
def infer_single_era_hml_residual(
    model: torch.nn.Module, device: torch.device,
    era_h_path: str, era_m_path: str, era_l_path: str,
    save_prefix: str, patch: int, stride: int,
    res_limit: float = 0.6, use_tanh: bool = True,
    fuse_weights=(0.70, 0.20, 0.10),
    fuse_heads=("main", "mid", "shallow"),
    ols_weights=None,
    do_refine: bool = True,
):
    """
    推理（与训练一致）：
      - out_ch==1: baseline=OLS(Eh,Em,El) -> 输出 save_prefix.tif（可 refine）
      - out_ch==3: baseline=[Eh,Em,El]   -> 输出 save_dir/{H,M,L}/stem.tif（默认不 refine）
    """
    Eh, prof_h = safe_read_tif(era_h_path)
    Em, prof_m = safe_read_tif(era_m_path)
    El, prof_l = safe_read_tif(era_l_path)
    assert_same_grid(prof_h, prof_m, "ERA_H", "ERA_M")
    assert_same_grid(prof_h, prof_l, "ERA_H", "ERA_L")

    Eh = np.clip(Eh, 0, 1); Em = np.clip(Em, 0, 1); El = np.clip(El, 0, 1)
    Hh, Ww = Eh.shape

    # ---- detect in_ch (whether using time encoding) ----
    in_ch = None
    try:
        in_ch = int(model.stem.conv1.conv.in_channels)  # for your model_unet.py
    except Exception:
        in_ch = None
    use_time_enc = (in_ch == 5)

    # ---- detect out channels C ----
    C = getattr(model, "out_ch", None)
    if C is None:
        # fallback: small dry run
        dummy = np.zeros((32, 32), dtype=np.float32)
        tile0 = np.stack([dummy, dummy, dummy], axis=0)
        if use_time_enc:
            tile0 = np.concatenate([tile0, dummy[None, ...], dummy[None, ...]], axis=0)
        t0 = torch.from_numpy(tile0[None, ...]).to(device)
        with autocast_ctx(device):
            outs0 = model(t0)
        C = int(outs0[0].shape[1])
    C = int(C)
    if C not in (1, 3):
        raise ValueError(f"Only support model output channels C=1 or C=3, got C={C}")

    # ---- OLS weights: only used when C==1 ----
    if C == 1:
        if ols_weights is None:
            ols_weights = DEFAULT_OLS_WEIGHTS
        if len(ols_weights) != 3:
            raise ValueError(f"ols_weights must be length 3 (WH,WM,WL), got {ols_weights}")
        WH, WM, WL = float(ols_weights[0]), float(ols_weights[1]), float(ols_weights[2])
    else:
        WH = WM = WL = None  # not used

    # hour angle (optional inputs)
    stem_in = os.path.splitext(os.path.basename(era_h_path))[0]
    try:
        hh = int(stem_in[-2:])
    except Exception:
        hh = 0
    ang = 2.0 * math.pi * (hh / 24.0)

    dev_str = ('cuda' if device.type == 'cuda' else 'cpu')

    # sliding
    wwin = np.ones((patch, patch), dtype=np.float32)
    pred = np.zeros((C, Hh, Ww), dtype=np.float32)
    weight = np.zeros((Hh, Ww), dtype=np.float32)

    ys = list(range(0, max(1, Hh - patch + 1), stride))
    xs = list(range(0, max(1, Ww - patch + 1), stride))
    if Hh > patch:
        lasty = Hh - patch
        if ys[-1] != lasty: ys.append(lasty)
    if Ww > patch:
        lastx = Ww - patch
        if xs[-1] != lastx: xs.append(lastx)

    head_map = {"main": 0, "deep": 1, "mid": 2, "shallow": 3}
    fuse_ids = []
    for name in fuse_heads:
        if name not in head_map:
            raise ValueError(f"Unknown head name in fuse_heads: {name}. Use one of {list(head_map.keys())}")
        fuse_ids.append(head_map[name])

    if len(fuse_ids) != len(fuse_weights):
        raise ValueError(f"fuse_heads and fuse_weights length mismatch: {len(fuse_ids)} vs {len(fuse_weights)}")

    wsum = float(sum(fuse_weights))
    if wsum <= 0:
        raise ValueError("sum(fuse_weights) must be > 0")
    fuse_weights = [float(w) / wsum for w in fuse_weights]

    for y in ys:
        for x in xs:
            th = Eh[y:y + patch, x:x + patch]
            tm = Em[y:y + patch, x:x + patch]
            tl = El[y:y + patch, x:x + patch]
            h0, w0 = th.shape

            ph = patch - h0
            pw = patch - w0
            if ph > 0 or pw > 0:
                th = np.pad(th, ((0, ph), (0, pw)), mode='edge')
                tm = np.pad(tm, ((0, ph), (0, pw)), mode='edge')
                tl = np.pad(tl, ((0, ph), (0, pw)), mode='edge')
                win = np.pad(wwin, ((0, ph), (0, pw)), mode='edge')
            else:
                win = wwin

            hsin = np.full_like(th, np.sin(ang), dtype=np.float32)
            hcos = np.full_like(th, np.cos(ang), dtype=np.float32)

            tile = np.stack([th, tm, tl], axis=0).astype(np.float32)
            if use_time_enc:
                tile = np.concatenate([tile, hsin[None, ...], hcos[None, ...]], axis=0)

            # baseline
            if C == 1:
                b_tile = np.clip((WH * th + WM * tm + WL * tl), 0.0, 1.0).astype(np.float32)
                b_t = torch.from_numpy(b_tile[None, None, ...]).to(device, non_blocking=True)
            else:
                b_tile = np.stack([th, tm, tl], axis=0).astype(np.float32)
                b_t = torch.from_numpy(b_tile[None, ...]).to(device, non_blocking=True)

            t = torch.from_numpy(tile[None, ...]).to(device, non_blocking=True)

            with autocast_ctx(device):
                outs = model(t)

            final_fused = None
            for w_i, head_i in zip(fuse_weights, fuse_ids):
                logit = outs[head_i]
                if logit.shape[-2:] != (patch, patch):
                    logit = F.interpolate(logit, size=(patch, patch), mode='bilinear', align_corners=False)

                final_hat, _ = residual_to_final(logit, b_t, res_limit=res_limit, use_tanh=use_tanh)
                final_fused = final_hat * w_i if final_fused is None else (final_fused + final_hat * w_i)

            out_np = final_fused.detach().float().cpu().numpy()[0]  # (C,patch,patch)
            out_np = np.clip(out_np, 0.0, 1.0).astype(np.float32)

            out_np = out_np[:, :h0, :w0]
            win_use = win[:h0, :w0]

            hh2 = min(Hh, y + h0)
            ww2 = min(Ww, x + w0)
            for c in range(C):
                pred[c, y:hh2, x:ww2] += out_np[c, :hh2 - y, :ww2 - x] * win_use[:hh2 - y, :ww2 - x]
            weight[y:hh2, x:ww2] += win_use[:hh2 - y, :ww2 - x]

    weight = np.where(weight == 0, 1.0, weight)
    C_raw = (pred / weight[None, ...]).astype(np.float32)
    C_raw = np.clip(C_raw, 0.0, 1.0).astype(np.float32)

    base_dir = os.path.dirname(save_prefix)
    stem = os.path.basename(save_prefix)

    # ===== C=3: write three tif in subdirs =====
    if C == 3:
        # 注意：你目前 refine 链是“总云”设计的；分层先不做 refine
        subnames = ["H", "M", "L"]
        for i, sub in enumerate(subnames):
            out_dir = os.path.join(base_dir, sub)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{stem}.tif")
            write_tif_like(prof_h, out_path, C_raw[i])
        return

    # ===== C=1: keep original behavior =====
    C_raw_1 = C_raw[0]
    if not do_refine:
        write_tif_like(prof_h, f"{save_prefix}.tif", C_raw_1)
        return

    evidence = np.nanmax(np.stack([Eh, Em, El], axis=0), axis=0).astype(np.float32)
    evidence = np.where(np.isfinite(evidence), evidence, 0.0).astype(np.float32)
    evidence_s = _box_mean_np_local(evidence, k=11)

    tau0, tau1 = 0.12, 0.28
    w_gate = np.clip((evidence_s - tau0) / (tau1 - tau0 + 1e-6), 0.0, 1.0).astype(np.float32)

    margin = 0.20
    cap = evidence_s + margin
    C_cap = np.minimum(C_raw_1, cap)
    C_raw_adj = w_gate * C_raw_1 + (1.0 - w_gate) * C_cap
    C_raw_adj = np.clip(C_raw_adj, 0.0, 1.0).astype(np.float32)

    C_refined = refine_detail_guided(
        C_raw_adj, Eh, Em, El,
        device=dev_str,
        guide_mode='maxgrad',
        gf_radius=8, gf_eps=1e-3,
        scales=(5, 11, 21),
        alpha_detail=(0.30, 0.22, 0.16),
        edge_boost=0.72,
        protect_smooth=True
    )
    C_refined = np.clip(C_refined, 0.0, 1.0).astype(np.float32)

    G = build_guidance_from_era(Eh, Em, El, guide_mode='maxgrad', device=dev_str)
    C_smooth = fast_guided_filter(G, C_refined, 10, 1e-3)
    C_smooth = np.clip(C_smooth, 0.0, 1.0).astype(np.float32)

    C_total = w_gate * C_refined + (1.0 - w_gate) * C_smooth
    C_total = np.clip(C_total, 0.0, 1.0).astype(np.float32)

    write_tif_like(prof_h, f"{save_prefix}.tif", C_total)


@torch.no_grad()
def batch_infer_residual(
    model, device, era_h_dir, era_m_dir, era_l_dir, save_dir,
    patch=128, stride=64, res_limit=0.6, use_tanh=True,
    ols_weights=None,
    do_refine: bool = True,
):
    os.makedirs(save_dir, exist_ok=True)
    H_files = {os.path.basename(p): p for p in glob.glob(os.path.join(era_h_dir, '*.tif'))}
    M_files = {os.path.basename(p): p for p in glob.glob(os.path.join(era_m_dir, '*.tif'))}
    L_files = {os.path.basename(p): p for p in glob.glob(os.path.join(era_l_dir, '*.tif'))}
    keys = sorted(list(set(H_files.keys()) & set(M_files.keys()) & set(L_files.keys())))
    if not keys:
        raise FileNotFoundError("ERA_H/M/L 没有同名文件。")

    for k in tqdm(keys, desc='Batch Inference (Residual)'):
        Eh_path = H_files[k]; Em_path = M_files[k]; El_path = L_files[k]
        stem = os.path.splitext(k)[0]
        save_prefix = os.path.join(save_dir, stem)

        infer_single_era_hml_residual(
            model, device, Eh_path, Em_path, El_path,
            save_prefix, patch, stride,
            res_limit=res_limit, use_tanh=use_tanh,
            fuse_weights=(0.70, 0.20, 0.10),
            fuse_heads=("main", "mid", "shallow"),
            ols_weights=ols_weights,
            do_refine=do_refine,
        )

    print(f"批量推理完成，共处理 {len(keys)} 个时次。输出目录: {save_dir}")
