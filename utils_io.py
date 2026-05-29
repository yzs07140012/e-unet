# utils_io.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os, glob, random
from typing import Tuple
import numpy as np
import torch
import rasterio
from contextlib import nullcontext

from config import NODATA_VAL

# ===== AMP 兼容封装 =====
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


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def safe_read_tif(path: str) -> Tuple[np.ndarray, dict]:
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        profile = src.profile
        nodata = profile.get("nodata", None)
        if nodata is not None:
            arr = np.where(arr == nodata, np.nan, arr)
        arr = np.where(arr <= -1e4, np.nan, arr)
    return arr, profile


def profile_fingerprint(p: dict):
    return (p.get("crs"), p.get("transform"), p.get("width"), p.get("height"))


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


def dataloader_worker_init_fn(worker_id: int):
    try:
        import numpy as _np, random as _random, torch as _torch
        base_seed = _torch.initial_seed() % (2**32)
        _np.random.seed(base_seed + worker_id)
        _random.seed(base_seed + worker_id)
        _torch.manual_seed(base_seed + worker_id)
    except Exception as _e:
        print(f"[worker_init_fn] seed setup failed: {repr(_e)}")


def list_pairs_hml(era_h_dir, era_m_dir, era_l_dir, mod_dir):
    def _map(dir_): return {os.path.basename(p): p for p in glob.glob(os.path.join(dir_, '*.tif'))}
    H=_map(era_h_dir); M=_map(era_m_dir); L=_map(era_l_dir); MOD=_map(mod_dir)
    keys = sorted(list(set(H.keys()) & set(M.keys()) & set(L.keys()) & set(MOD.keys())))
    if not keys: raise FileNotFoundError("H/M/L/MOD 之间没有同名文件。")
    return [H[k] for k in keys],[M[k] for k in keys],[L[k] for k in keys],[MOD[k] for k in keys]

def list_pairs_hml3(era_h_dir, era_m_dir, era_l_dir, mod_h_dir, mod_m_dir, mod_l_dir):
    def _map(dir_):
        return {os.path.basename(p): p for p in glob.glob(os.path.join(dir_, '*.tif'))}
    H=_map(era_h_dir); M=_map(era_m_dir); L=_map(era_l_dir)
    MH=_map(mod_h_dir); MM=_map(mod_m_dir); ML=_map(mod_l_dir)

    keys = sorted(list(set(H) & set(M) & set(L) & set(MH) & set(MM) & set(ML)))
    if not keys:
        raise FileNotFoundError("ERA_H/M/L 与 MODIS_H/M/L 之间没有同名文件。")

    return (
        [H[k] for k in keys], [M[k] for k in keys], [L[k] for k in keys],
        [MH[k] for k in keys], [MM[k] for k in keys], [ML[k] for k in keys]
    )

