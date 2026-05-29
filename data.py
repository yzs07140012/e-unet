# dataset.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os, glob, random, math, re
from typing import Tuple, List
import numpy as np
import torch
from torch.utils.data import Dataset
import rasterio

# ====== baseline weights (OLS, no intercept) ======
WH, WM, WL = 0.28828538, 0.29783626, 0.35323826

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

def list_pairs_hml3(era_h_dir, era_m_dir, era_l_dir, mod_h_dir, mod_m_dir, mod_l_dir):
    def _map(dir_):
        return {os.path.basename(p): p for p in glob.glob(os.path.join(dir_, '*.tif'))}
    H=_map(era_h_dir); M=_map(era_m_dir); L=_map(era_l_dir)
    MH=_map(mod_h_dir); MM=_map(mod_m_dir); ML=_map(mod_l_dir)

    keys = sorted(list(set(H.keys()) & set(M.keys()) & set(L.keys()) & set(MH.keys()) & set(MM.keys()) & set(ML.keys())))
    if not keys:
        raise FileNotFoundError("ERA H/M/L 与 MODIS H/M/L 之间没有同名文件。")

    return (
        [H[k] for k in keys],
        [M[k] for k in keys],
        [L[k] for k in keys],
        [MH[k] for k in keys],
        [MM[k] for k in keys],
        [ML[k] for k in keys],
    )


def dataloader_worker_init_fn(worker_id: int):
    try:
        import numpy as _np, random as _random, torch as _torch
        base_seed = _torch.initial_seed() % (2**32)
        _np.random.seed(base_seed + worker_id)
        _random.seed(base_seed + worker_id)
        _torch.manual_seed(base_seed + worker_id)
    except Exception as _e:
        print(f"[worker_init_fn] seed setup failed: {repr(_e)}")


class CloudCorrectDatasetResidual(Dataset):
    """
    3输入3输出（残差训练）：

    输出：
      x:       [3,H,W] = Eh,Em,El
      y_modis: [3,H,W] = MODIS_H, MODIS_M, MODIS_L
      m:       [3,H,W] mask（每层独立）
      b:       [3,H,W] baseline（这里用 ERA 三层本身）
      y_res:   [3,H,W] residual label = y_modis - b
    """
    def __init__(self, era_h_files, era_m_files, era_l_files,
                 mod_h_files, mod_m_files, mod_l_files,
                 *, patch=256, stride=128, augment=True,
                 hflip_p=0.5, vflip_p=0.5, rot90_p=0.5,
                 min_valid_ratio=0.02, min_valid_pixels=1024,
                 affine_p=0.1, affine_scale=0.04, affine_shift=0.015,
                 noise_p=0.1, noise_sigma=0.015,
                 cutout_p=0.05, cutout_box=(32,64)):
        assert len(mod_h_files) > 0
        n = len(mod_h_files)
        assert len(era_h_files)==n==len(era_m_files)==len(era_l_files)==len(mod_m_files)==len(mod_l_files)

        self.era_h_files, self.era_m_files, self.era_l_files = era_h_files, era_m_files, era_l_files
        self.mod_h_files, self.mod_m_files, self.mod_l_files = mod_h_files, mod_m_files, mod_l_files

        self.patch, self.stride = int(patch), int(stride)
        self.augment = bool(augment)
        self.hflip_p, self.vflip_p, self.rot90_p = float(hflip_p), float(vflip_p), float(rot90_p)
        self.min_valid_ratio, self.min_valid_pixels = float(min_valid_ratio), int(min_valid_pixels)
        self.affine_p, self.affine_scale, self.affine_shift = float(affine_p), float(affine_scale), float(affine_shift)
        self.noise_p, self.noise_sigma = float(noise_p), float(noise_sigma)
        self.cutout_p, self.cutout_box = float(cutout_p), tuple(cutout_box)

        # cache whole rasters
        self.cache = []
        ref_fp = None
        for i in range(n):
            tgtH, p_hm = safe_read_tif(self.mod_h_files[i])
            tgtM, p_mm = safe_read_tif(self.mod_m_files[i])
            tgtL, p_lm = safe_read_tif(self.mod_l_files[i])

            eh,  p_h   = safe_read_tif(self.era_h_files[i])
            em,  p_m   = safe_read_tif(self.era_m_files[i])
            el,  p_l   = safe_read_tif(self.era_l_files[i])

            if not (profile_fingerprint(p_hm) == profile_fingerprint(p_mm) ==
                    profile_fingerprint(p_lm) == profile_fingerprint(p_h) ==
                    profile_fingerprint(p_m)  == profile_fingerprint(p_l)):
                raise AssertionError("网格不一致：ERA/MODIS 不是同一 CRS/transform/width/height。")

            cur_fp = profile_fingerprint(p_hm)
            if ref_fp is None: ref_fp = cur_fp
            elif cur_fp != ref_fp: raise AssertionError("跨文件网格不一致。")

            self.cache.append((
                np.clip(tgtH,0,1), np.clip(tgtM,0,1), np.clip(tgtL,0,1),
                np.clip(eh,0,1),   np.clip(em,0,1),   np.clip(el,0,1),
                p_hm
            ))

        # build sliding index
        with rasterio.open(self.mod_h_files[0]) as ref0:
            H, W = ref0.height, ref0.width

        raw_index = []
        for i in range(n):
            for y in range(0, max(1, H - self.patch + 1), self.stride):
                for x in range(0, max(1, W - self.patch + 1), self.stride):
                    raw_index.append((i, y, x))

        # valid-pixel filtering（用“任一层有效”来判定 patch 是否保留，更稳）
        def build_with_threshold(ratio_thr, pix_thr):
            kept = []
            for (file_i, y, x) in raw_index:
                tgtH,tgtM,tgtL, eh,em,el,_ = self.cache[file_i]
                y2, x2 = y + self.patch, x + self.patch

                def _crop_pad(a):
                    t = a[y:y2, x:x2]
                    ph = self.patch - t.shape[0]; pw = self.patch - t.shape[1]
                    if (ph > 0) or (pw > 0):
                        t = np.pad(t, ((0,max(0,ph)),(0,max(0,pw))), mode='edge')
                    return t

                tH=_crop_pad(tgtH); tM=_crop_pad(tgtM); tL=_crop_pad(tgtL)
                eH=_crop_pad(eh);   eM=_crop_pad(em);   eL=_crop_pad(el)

                vH = np.isfinite(tH) & np.isfinite(eH)
                vM = np.isfinite(tM) & np.isfinite(eM)
                vL = np.isfinite(tL) & np.isfinite(eL)
                valid_any = vH | vM | vL

                valid_pixels = int(valid_any.sum())
                if (valid_pixels / float(self.patch * self.patch) >= ratio_thr) and (valid_pixels >= pix_thr):
                    kept.append((file_i, y, x))
            return kept

        tries = [(self.min_valid_ratio, self.min_valid_pixels),
                 (max(0.01, self.min_valid_ratio*0.5), max(256, self.min_valid_pixels//2)),
                 (0.0, 0)]
        self.index = None
        for (rt, pt) in tries:
            kept = build_with_threshold(rt, pt)
            print(f"[DatasetResidual-3ch] kept patches: {len(kept)} (ratio_thr={rt:.4f}, pix_thr={pt})")
            if len(kept) > 0:
                self.index = kept
                break
        if not self.index:
            raise RuntimeError("没有任何 patch 通过有效像元过滤。")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        file_i, y, x = self.index[idx]
        tgtH,tgtM,tgtL, eh,em,el,_ = self.cache[file_i]

        y2, x2 = y + self.patch, x + self.patch

        def _crop_pad(a):
            t = a[y:y2, x:x2]
            ph = self.patch - t.shape[0]; pw = self.patch - t.shape[1]
            if (ph > 0) or (pw > 0):
                t = np.pad(t, ((0,max(0,ph)),(0,max(0,pw))), mode='edge')
            return t

        tH=_crop_pad(tgtH); tM=_crop_pad(tgtM); tL=_crop_pad(tgtL)
        eH=_crop_pad(eh);   eM=_crop_pad(em);   eL=_crop_pad(el)

        # 每层独立 mask（关键）
        vH = np.isfinite(tH) & np.isfinite(eH)
        vM = np.isfinite(tM) & np.isfinite(eM)
        vL = np.isfinite(tL) & np.isfinite(eL)

        # geometric aug
        if self.augment:
            if random.random() < self.hflip_p:
                eH = np.flip(eH, 1).copy(); eM = np.flip(eM, 1).copy(); eL = np.flip(eL, 1).copy()
                tH = np.flip(tH, 1).copy(); tM = np.flip(tM, 1).copy(); tL = np.flip(tL, 1).copy()
                vH = np.flip(vH, 1).copy(); vM = np.flip(vM, 1).copy(); vL = np.flip(vL, 1).copy()
            if random.random() < self.vflip_p:
                eH = np.flip(eH, 0).copy(); eM = np.flip(eM, 0).copy(); eL = np.flip(eL, 0).copy()
                tH = np.flip(tH, 0).copy(); tM = np.flip(tM, 0).copy(); tL = np.flip(tL, 0).copy()
                vH = np.flip(vH, 0).copy(); vM = np.flip(vM, 0).copy(); vL = np.flip(vL, 0).copy()
            if random.random() < self.rot90_p:
                k = random.choice([1,2,3])
                eH = np.rot90(eH,k).copy(); eM = np.rot90(eM,k).copy(); eL = np.rot90(eL,k).copy()
                tH = np.rot90(tH,k).copy(); tM = np.rot90(tM,k).copy(); tL = np.rot90(tL,k).copy()
                vH = np.rot90(vH,k).copy(); vM = np.rot90(vM,k).copy(); vL = np.rot90(vL,k).copy()

        # intensity/noise/cutout（对输入做增强；标签不做）
        if self.augment:
            if random.random() < self.affine_p:
                a,b = float(self.affine_scale), float(self.affine_shift)
                s_h = 1+random.uniform(-a,a); t_h = random.uniform(-b,b)
                s_m = 1+random.uniform(-a,a); t_m = random.uniform(-b,b)
                s_l = 1+random.uniform(-a,a); t_l = random.uniform(-b,b)
                eH = np.clip(eH*s_h + t_h, 0, 1)
                eM = np.clip(eM*s_m + t_m, 0, 1)
                eL = np.clip(eL*s_l + t_l, 0, 1)
            if random.random() < self.noise_p:
                sigma = float(self.noise_sigma)
                eH = np.clip(eH + np.random.normal(0, sigma, eH.shape).astype(np.float32), 0, 1)
                eM = np.clip(eM + np.random.normal(0, sigma, eM.shape).astype(np.float32), 0, 1)
                eL = np.clip(eL + np.random.normal(0, sigma, eL.shape).astype(np.float32), 0, 1)
            if random.random() < self.cutout_p:
                HH,WW = eH.shape
                sz = random.randint(self.cutout_box[0], self.cutout_box[1])
                cy = random.randint(0, max(0, HH-1)); cx = random.randint(0, max(0, WW-1))
                y1=max(0,cy-sz//2); y2=min(HH,cy+sz//2); x1=max(0,cx-sz//2); x2=min(WW,cx+sz//2)
                eH[y1:y2,x1:x2]=0.5; eM[y1:y2,x1:x2]=0.5; eL[y1:y2,x1:x2]=0.5
                vH[y1:y2,x1:x2]=False; vM[y1:y2,x1:x2]=False; vL[y1:y2,x1:x2]=False

        # x: [3,H,W]
        x_np = np.stack([eH, eM, eL], axis=0).astype(np.float32)

        # y_modis: [3,H,W]
        y_modis = np.stack([tH, tM, tL], axis=0).astype(np.float32)

        # baseline b: [3,H,W]（用 ERA 三层本身）
        baseline = x_np.copy()

        # residual label: [3,H,W]
        y_res = (y_modis - baseline).astype(np.float32)

        # mask m: [3,H,W]
        m_np = np.stack([vH, vM, vL], axis=0).astype(np.float32)

        x = torch.tensor(x_np, dtype=torch.float32)
        y = torch.tensor(y_modis, dtype=torch.float32)
        m = torch.tensor(m_np, dtype=torch.float32)
        b = torch.tensor(baseline, dtype=torch.float32)
        r = torch.tensor(y_res, dtype=torch.float32)
        return x, y, m, b, r

