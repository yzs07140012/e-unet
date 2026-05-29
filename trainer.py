# train.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os, json, math, random, re, csv
from datetime import datetime
from typing import Dict

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from contextlib import nullcontext

from data import CloudCorrectDatasetResidual, list_pairs_hml3, dataloader_worker_init_fn

from utils_io import safe_read_tif, assert_same_grid

from model import UNetRDCB_DS
from model_plain_unet import PlainUNet

from losses import (
    mae_masked,
    residual_supervision_loss,
    residual_to_final,
    corr_loss_masked,   # NEW
)


# ===== AMP compatibility =====
try:
    from torch.cuda.amp import autocast as cuda_autocast, GradScaler as CudaGradScaler
    _HAS_CUDA_AMP = True
except Exception:
    cuda_autocast = None
    CudaGradScaler = None
    _HAS_CUDA_AMP = False


class OptunaPruned(RuntimeError):
    """用于 Optuna 剪枝的轻量异常（避免用字符串判断）。"""
    pass


class _DummyScaler:
    def __init__(self, enabled: bool = False): self.enabled = enabled
    def scale(self, loss): return loss
    def unscale_(self, optimizer): pass
    def step(self, optimizer): optimizer.step()
    def update(self): pass


def autocast_ctx(device: torch.device):
    if device.type == 'cuda' and _HAS_CUDA_AMP:
        return cuda_autocast()
    return nullcontext()


# ===== EMA helper =====
class EmaHelper:
    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.decay = float(decay)
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        self._backup = None

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n not in self.shadow:
                self.shadow[n] = p.detach().clone()
            else:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        self._backup = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if self._backup is None:
            return
        for n, p in model.named_parameters():
            if p.requires_grad and n in self._backup:
                p.data.copy_(self._backup[n])
        self._backup = None


@torch.no_grad()
def metrics_masked_prob(pred01, target01, mask) -> Dict[str, float]:
    """仅用于评估指标（不参与 loss）。"""
    m = mask > 0.5
    if m.sum() < 1:
        return {k: float('nan') for k in ['MAE', 'RMSE', 'Bias', 'R2', 'Corr']}
    p = pred01[m].clamp(0, 1)
    t = torch.nan_to_num(target01, nan=0.0)[m].clamp(0, 1)

    mae = torch.mean(torch.abs(p - t)).item()
    rmse = torch.sqrt(torch.mean((p - t) ** 2)).item()
    bias = torch.mean(p - t).item()

    t_mean = torch.mean(t)
    ss_tot = torch.sum((t - t_mean) ** 2)
    ss_res = torch.sum((t - p) ** 2)
    r2 = (1 - (ss_res / (ss_tot + 1e-12))).item()

    p_mean = torch.mean(p)
    num = torch.sum((p - p_mean) * (t - t_mean))
    den = torch.sqrt(torch.sum((p - p_mean) ** 2) * torch.sum((t - t_mean) ** 2) + 1e-12)
    corr = (num / den).item() if den > 0 else float('nan')

    return {'MAE': mae, 'RMSE': rmse, 'Bias': bias, 'R2': r2, 'Corr': corr}


class TrainerResidual:
    """
    正确的残差训练（你现在要的版本）：
      网络输出 -> residual
      final = clamp(baseline + residual, 0,1)

    Loss 由两部分组成：
      1) MAE(final, MODIS)
      2) MAE(residual, (MODIS - baseline))   <-- 这句就是“正确残差模型”
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('Device:', self.device)

        eh, em, el, mh, mm, ml = list_pairs_hml3(
            cfg['paths']['era_h_dir'], cfg['paths']['era_m_dir'], cfg['paths']['era_l_dir'],
            cfg['paths']['mod_h_dir'], cfg['paths']['mod_m_dir'], cfg['paths']['mod_l_dir'],
        )

        # ===== split by DAY (MODIS only 1~2 obs per day) =====
        def _parse_dt(path_or_stem: str):
            stem = os.path.splitext(os.path.basename(path_or_stem))[0]
            m = re.search(r'(20\d{2})(\d{2})(\d{2})(\d{2})', stem)
            if not m:
                return None
            y, mo, d, h = map(int, m.groups())
            try:
                return datetime(y, mo, d, h)
            except:
                return None

        day_to_indices = {}
        no_dt_indices = []

        # 用 MODIS 高云文件名作为时间解析基准（假设 H/M/L 三层同名）
        for i, p in enumerate(mh):
            dt = _parse_dt(p)
            if dt is None:
                no_dt_indices.append(i)
                continue
            day_key = dt.strftime("%Y%m%d")
            day_to_indices.setdefault(day_key, []).append(i)

        day_keys = sorted(day_to_indices.keys())

        seed = int(cfg["train"].get("seed", 42))
        time_split = bool(cfg["train"].get("time_split", True))

        if time_split:
            keys_sorted = day_keys  # strict: earlier->train, later->val/test
        else:
            rnd = random.Random(seed)
            keys_sorted = day_keys[:]
            rnd.shuffle(keys_sorted)

        # ---- train/val/test split by day ----
        train_ratio = float(cfg["train"].get("train_ratio", 0.7))
        val_ratio = float(cfg["train"].get("val_ratio", 0.2))
        # test_ratio 默认为剩余
        test_ratio = float(cfg["train"].get("test_ratio", max(0.0, 1.0 - train_ratio - val_ratio)))

        s = train_ratio + val_ratio + test_ratio
        if s <= 0:
            train_ratio, val_ratio, test_ratio = 0.7, 0.2, 0.1
        else:
            train_ratio, val_ratio, test_ratio = train_ratio / s, val_ratio / s, test_ratio / s

        n_days = len(keys_sorted)
        n_tr_days = max(1, int(train_ratio * n_days))
        n_va_days = max(1, int(val_ratio * n_days))
        tr_days = keys_sorted[:n_tr_days]
        va_days = keys_sorted[n_tr_days:n_tr_days + n_va_days]
        te_days = keys_sorted[n_tr_days + n_va_days:]  # rest for test (may be empty)

        tr_idx = [i for k in tr_days for i in day_to_indices[k]]
        va_idx = [i for k in va_days for i in day_to_indices[k]]
        te_idx = [i for k in te_days for i in day_to_indices[k]]

        # 未解析时间的样本：放 train（避免泄露到 val/test）
        tr_idx.extend(no_dt_indices)

        print(f"[SplitByDay] days_total={n_days}, train_days={len(tr_days)}, val_days={len(va_days)}, test_days={len(te_days)}")
        print(f"[SplitByDay] train_samples={len(tr_idx)}, val_samples={len(va_idx)}, test_samples={len(te_idx)}, no_dt_samples={len(no_dt_indices)}")

        tr_eh = [eh[i] for i in tr_idx];
        tr_em = [em[i] for i in tr_idx];
        tr_el = [el[i] for i in tr_idx]
        tr_mh = [mh[i] for i in tr_idx];
        tr_mm = [mm[i] for i in tr_idx];
        tr_ml = [ml[i] for i in tr_idx]

        va_eh = [eh[i] for i in va_idx];
        va_em = [em[i] for i in va_idx];
        va_el = [el[i] for i in va_idx]
        va_mh = [mh[i] for i in va_idx];
        va_mm = [mm[i] for i in va_idx];
        va_ml = [ml[i] for i in va_idx]

        te_eh = [eh[i] for i in te_idx];
        te_em = [em[i] for i in te_idx];
        te_el = [el[i] for i in te_idx]
        te_mh = [mh[i] for i in te_idx];
        te_mm = [mm[i] for i in te_idx];
        te_ml = [ml[i] for i in te_idx]

        # 保存整图文件列表，供训练结束后 best 模型做逐小时平均验证
        self.va_files = {
            "eh": va_eh, "em": va_em, "el": va_el,
            "mh": va_mh, "mm": va_mm, "ml": va_ml,
        }
        self.te_files = {
            "eh": te_eh, "em": te_em, "el": te_el,
            "mh": te_mh, "mm": te_mm, "ml": te_ml,
        }

        use_cuda = (self.device.type == 'cuda')
        pin_mem = cfg['train'].get('pin_memory', use_cuda)

        # ---- datasets ----
        self.tr_ds = CloudCorrectDatasetResidual(
            tr_eh, tr_em, tr_el,
            tr_mh, tr_mm, tr_ml,
            patch=cfg['train']['patch'], stride=cfg['train']['stride'], augment=True,
            hflip_p=cfg['train'].get('hflip_p', 0.5),
            vflip_p=cfg['train'].get('vflip_p', 0.5),
            rot90_p=cfg['train'].get('rot90_p', 0.5),
            min_valid_ratio=cfg['train'].get('min_valid_ratio', 0.02),
            min_valid_pixels=cfg['train'].get('min_valid_pixels', 1024),
            affine_p=cfg['train'].get('affine_p', 0.1),
            affine_scale=cfg['train'].get('affine_scale', 0.04),
            affine_shift=cfg['train'].get('affine_shift', 0.015),
            noise_p=cfg['train'].get('noise_p', 0.1),
            noise_sigma=cfg['train'].get('noise_sigma', 0.015),
            cutout_p=cfg['train'].get('cutout_p', 0.05),
            cutout_box=tuple(cfg['train'].get('cutout_box', (32, 64))),
        )

        self.va_ds = CloudCorrectDatasetResidual(
            va_eh, va_em, va_el,
            va_mh, va_mm, va_ml,
            patch=cfg['train']['patch'], stride=cfg['train']['stride'], augment=False,
            hflip_p=0.0, vflip_p=0.0, rot90_p=0.0,
            min_valid_ratio=cfg['train'].get('min_valid_ratio', 0.02),
            min_valid_pixels=cfg['train'].get('min_valid_pixels', 1024),
        )

        self.te_ds = None
        if len(te_mh) > 0:
            self.te_ds = CloudCorrectDatasetResidual(
                te_eh, te_em, te_el,
                te_mh, te_mm, te_ml,
                patch=cfg['train']['patch'], stride=cfg['train']['stride'], augment=False,
                hflip_p=0.0, vflip_p=0.0, rot90_p=0.0,
                min_valid_ratio=cfg['train'].get('min_valid_ratio', 0.02),
                min_valid_pixels=cfg['train'].get('min_valid_pixels', 1024),
            )

        # ---- dataloaders ----
        self.tr_dl = DataLoader(
            self.tr_ds,
            batch_size=cfg['train']['batch_size'],
            shuffle=True,
            num_workers=cfg['train']['workers'],
            pin_memory=pin_mem,
            persistent_workers=cfg['train'].get('persistent_workers', False),
            drop_last=True,
            worker_init_fn=dataloader_worker_init_fn
        )

        self.va_dl = DataLoader(
            self.va_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_mem
        )

        self.te_dl = None
        if self.te_ds is not None:
            self.te_dl = DataLoader(
                self.te_ds,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                pin_memory=pin_mem
            )

        # ---- model ----
        out_ch = int(cfg['model'].get('out_channels', 1))
        arch = str(cfg['model'].get('arch', 'eunet')).lower()

        if arch == 'eunet':
            self.model = UNetRDCB_DS(
                in_ch=cfg['model']['in_channels'],
                out_ch=out_ch,
                base=cfg['model']['base_ch'],
                num_scales=cfg['model']['num_scales'],
                use_rdcb_stem=cfg['model']['use_rdcb_stem'],
                use_rdcb_bottleneck=cfg['model']['use_rdcb_bottleneck'],
                use_hybrid_attn=cfg['model']['use_hybrid_attn'],
                drop_p=cfg['model'].get('dropout_p', 0.1),
                reduction=cfg['model'].get('attn_reduction', 16)
            ).to(self.device)

        elif arch == 'unet':
            self.model = PlainUNet(
                in_ch=cfg['model']['in_channels'],
                out_ch=out_ch,
                base=cfg['model']['base_ch'],
                num_scales=cfg['model']['num_scales'],
                drop_p=cfg['model'].get('dropout_p', 0.1),
            ).to(self.device)

        else:
            raise ValueError(f"Unknown model arch: {arch}")

        # ---- loss weights ----
        self.lambda_res = float(cfg['train'].get('lambda_res', 1.0))  # 残差监督强度（关键）
        self.lambda_corr = float(cfg['train'].get('lambda_corr', 0.0))
        self.res_limit = float(cfg['train'].get('res_limit', 0.6))
        self.use_tanh = bool(cfg['train'].get('res_use_tanh', True))

        # ---- optimizer ----
        self.opt = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg['train']['lr'],
            weight_decay=cfg['train']['weight_decay'],
            betas=(0.9, 0.999)
        )

        self.scaler = (CudaGradScaler(enabled=True) if (self.device.type == 'cuda' and _HAS_CUDA_AMP)
                       else _DummyScaler(enabled=False))

        self.ema = EmaHelper(self.model, 0.9995)

        # ---- Warmup + Cosine ----
        from torch.optim.lr_scheduler import LambdaLR
        total_epochs = int(cfg['train']['epochs'])
        warmup_epochs = int(cfg['train'].get('warmup_epochs', 2))
        peak_mul = float(cfg['train'].get('peak_mul', 1.0))
        eta_min_ratio = float(cfg['train'].get('eta_min_ratio', 0.15))

        base_lr = float(cfg['train']['lr'])
        eta_min = base_lr * eta_min_ratio

        def _lr_lambda(ep: int):
            e = ep + 1
            if warmup_epochs > 0 and e <= warmup_epochs:
                return 1.0 + (peak_mul - 1.0) * (e / float(warmup_epochs))
            denom = max(1, (total_epochs - warmup_epochs))
            t = (e - warmup_epochs) / float(denom)
            t = min(max(t, 0.0), 1.0)
            low = (eta_min / base_lr)
            high = peak_mul
            return low + 0.5 * (high - low) * (1.0 + math.cos(math.pi * t))

        self.lr_scheduler = LambdaLR(self.opt, lr_lambda=_lr_lambda)

        self.accum_steps = int(cfg['train'].get('accum_steps', 2))
        self.ds_weights = cfg['train'].get('ds_weights', [1.0, 0.12, 0.05, 0.02])
        self.current_epoch = 0

        # ---- best selection (use val MAE) ----
        self.best_val_mae = float('inf')

    def _ds_weights_for_epoch(self):
        base = self.cfg['train'].get('ds_weights', [1.0, 0.12, 0.05, 0.02])
        if self.current_epoch <= 10:
            return base[:4]
        if self.current_epoch >= 30:
            return [1.0, 0.0, 0.0, 0.0]
        p = (self.current_epoch - 10) / 20.0
        return [1.0, (1 - p) * base[1], (1 - p) * base[2], (1 - p) * base[3]]

    def _match_channels(self, t: torch.Tensor, C: int) -> torch.Tensor:
        """把 t 的通道数变成 C：1->C 用 expand；C->C 原样；其他直接报错。"""
        if t is None:
            return None
        if t.dim() != 4:
            raise ValueError(f"Expect 4D tensor (N,C,H,W), got {t.shape}")
        if t.shape[1] == C:
            return t
        if t.shape[1] == 1:
            return t.expand(-1, C, -1, -1)
        raise ValueError(f"Channel mismatch: tensor has C={t.shape[1]} but need C={C}")

    def _ensure_same_hw(self, t: torch.Tensor, H: int, W: int) -> torch.Tensor:
        if t.shape[-2:] == (H, W):
            return t
        return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)

    def _multi_output_loss(self, logits_list, y_modis, b, m, y_res):
        H, W = y_modis.shape[-2:]
        C = int(logits_list[0].shape[1])  # 主 head 的通道数

        # 对齐到 (N,C,H,W)
        y_modis = self._match_channels(y_modis, C)
        b = self._match_channels(b, C)
        m = self._match_channels(m, C)
        y_res = self._match_channels(y_res, C)

        total = 0.0

        for i, logit in enumerate(logits_list):
            if i >= len(self.ds_weights):
                break
            w = float(self.ds_weights[i])
            if w <= 0:
                continue

            logit = self._ensure_same_hw(logit, H, W)

            # b 也确保同分辨率（一般本来就同）
            b_i = self._ensure_same_hw(b, H, W)
            y_i = self._ensure_same_hw(y_modis, H, W)
            m_i = self._ensure_same_hw(m, H, W)
            yres_i = self._ensure_same_hw(y_res, H, W)

            final_hat, res_hat = residual_to_final(logit, b_i, res_limit=self.res_limit, use_tanh=self.use_tanh)

            l_final = mae_masked(final_hat, y_i, m_i)
            l_res = residual_supervision_loss(res_hat, yres_i, m_i)

            if self.lambda_corr > 0:
                l_corr = corr_loss_masked(final_hat, y_i, m_i)
            else:
                l_corr = final_hat.new_tensor(0.0)

            total = total + w * (l_final + self.lambda_res * l_res + self.lambda_corr * l_corr)

        # logging: main head
        main = self._ensure_same_hw(logits_list[0], H, W)
        b0 = self._ensure_same_hw(b, H, W)
        y0 = self._ensure_same_hw(y_modis, H, W)
        m0 = self._ensure_same_hw(m, H, W)
        r0 = self._ensure_same_hw(y_res, H, W)

        final_main, res_main = residual_to_final(main, b0, res_limit=self.res_limit, use_tanh=self.use_tanh)
        l_final_m = mae_masked(final_main, y0, m0)
        l_res_m = residual_supervision_loss(res_main, r0, m0)

        # ===== NEW: corr loss（只用于日志 & 监控）=====
        l_corr_m = (
            corr_loss_masked(final_main, y0, m0)
            if self.lambda_corr > 0
            else final_main.new_tensor(0.0)
        )
        return total, l_final_m, l_res_m, l_corr_m, final_main


    def one_epoch(self, train=True, epoch=0):
        loader = self.tr_dl if train else self.va_dl
        self.model.train(train)

        if not train:
            self.ema.apply_to(self.model)

        self.current_epoch = epoch
        self.ds_weights = self._ds_weights_for_epoch()

        bar = tqdm(loader, desc=f"{'Train' if train else 'Valid'} {epoch}")
        meter_loss = 0.0
        sum_lfinal = 0.0
        sum_lres = 0.0
        sum_lcorr = 0.0  # NEW
        n_batches = 0

        # metrics accum (for final_main) --- support C=1 or C=3
        total_px_all = 0.0
        sum_abs_all = sum_se_all = sum_e_all = 0.0
        sum_t_all = sum_t2_all = sum_p_all = sum_p2_all = sum_tp_all = 0.0

        # per-channel accum (C dynamic; init lazily)
        ch_total_px = None
        ch_sum_abs = ch_sum_se = ch_sum_e = None
        ch_sum_t = ch_sum_t2 = ch_sum_p = ch_sum_p2 = ch_sum_tp = None


        for x, y_modis, m, b, y_res in bar:
            x = x.to(self.device, non_blocking=True)
            y_modis = y_modis.to(self.device, non_blocking=True)
            m = m.to(self.device, non_blocking=True)
            b = b.to(self.device, non_blocking=True)
            y_res = y_res.to(self.device, non_blocking=True)

            if train:
                with autocast_ctx(self.device):
                    logits_list = self.model(x)
                    loss, lfinal, lres, lcorr, final_main = self._multi_output_loss(logits_list, y_modis, b, m, y_res)


                if torch.isfinite(loss):
                    loss_acc = loss / max(1, self.accum_steps)
                    self.scaler.scale(loss_acc).backward()
                    self._accum_i = getattr(self, "_accum_i", 0) + 1
                    if self._accum_i % self.accum_steps == 0:
                        self.scaler.unscale_(self.opt)
                        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                        self.scaler.step(self.opt)
                        self.scaler.update()
                        self.opt.zero_grad(set_to_none=True)
                        self.ema.update(self.model)
            else:
                with autocast_ctx(self.device):
                    logits_list = self.model(x)
                    loss, lfinal, lres, lcorr, final_main = self._multi_output_loss(logits_list, y_modis, b, m, y_res)


            # metrics on final_main
            # metrics on final_main (support 1ch/3ch, also per-channel)
            with torch.no_grad():
                C = int(final_main.shape[1])

                # lazy init per-channel accum
                if ch_total_px is None:
                    ch_total_px = [0.0 for _ in range(C)]
                    ch_sum_abs = [0.0 for _ in range(C)]
                    ch_sum_se = [0.0 for _ in range(C)]
                    ch_sum_e = [0.0 for _ in range(C)]
                    ch_sum_t = [0.0 for _ in range(C)]
                    ch_sum_t2 = [0.0 for _ in range(C)]
                    ch_sum_p = [0.0 for _ in range(C)]
                    ch_sum_p2 = [0.0 for _ in range(C)]
                    ch_sum_tp = [0.0 for _ in range(C)]

                # expand y/m to C channels if needed
                yC = y_modis
                mC = m
                if yC.shape[1] != C:
                    if yC.shape[1] == 1:
                        yC = yC.expand(-1, C, -1, -1)
                    else:
                        raise ValueError(f"y_modis channel mismatch: {yC.shape} vs C={C}")
                if mC.shape[1] != C:
                    if mC.shape[1] == 1:
                        mC = mC.expand(-1, C, -1, -1)
                    else:
                        raise ValueError(f"mask channel mismatch: {mC.shape} vs C={C}")

                # overall metrics: flatten all channels together
                mm_all = (mC > 0.5)
                if mm_all.sum() > 0:
                    p_all = final_main[mm_all].clamp(0, 1)
                    t_all = torch.nan_to_num(yC, nan=0.0)[mm_all].clamp(0, 1)
                    diff_all = p_all - t_all
                    num_all = float(p_all.numel())

                    total_px_all += num_all
                    sum_abs_all += float(torch.sum(torch.abs(diff_all)))
                    sum_se_all += float(torch.sum(diff_all * diff_all))
                    sum_e_all += float(torch.sum(diff_all))
                    sum_t_all += float(torch.sum(t_all));
                    sum_t2_all += float(torch.sum(t_all * t_all))
                    sum_p_all += float(torch.sum(p_all));
                    sum_p2_all += float(torch.sum(p_all * p_all))
                    sum_tp_all += float(torch.sum(p_all * t_all))

                # per-channel metrics
                for c in range(C):
                    mm = (mC[:, c:c + 1] > 0.5)
                    if mm.sum() < 1:
                        continue
                    p = final_main[:, c:c + 1][mm].clamp(0, 1)
                    t = torch.nan_to_num(yC[:, c:c + 1], nan=0.0)[mm].clamp(0, 1)
                    diff = p - t
                    num = float(p.numel())

                    ch_total_px[c] += num
                    ch_sum_abs[c] += float(torch.sum(torch.abs(diff)))
                    ch_sum_se[c] += float(torch.sum(diff * diff))
                    ch_sum_e[c] += float(torch.sum(diff))
                    ch_sum_t[c] += float(torch.sum(t));
                    ch_sum_t2[c] += float(torch.sum(t * t))
                    ch_sum_p[c] += float(torch.sum(p));
                    ch_sum_p2[c] += float(torch.sum(p * p))
                    ch_sum_tp[c] += float(torch.sum(p * t))

            meter_loss += float(loss.item())
            sum_lfinal += float(lfinal.item())
            sum_lres += float(lres.item())
            sum_lcorr += float(lcorr.item())  # NEW
            n_batches += 1

            if total_px_all > 0:
                mae = sum_abs_all / total_px_all
                rmse = math.sqrt(sum_se_all / total_px_all)
                t_mean = sum_t_all / total_px_all
                ss_tot = max(sum_t2_all - total_px_all * (t_mean ** 2), 1e-12)
                ss_res = sum_se_all
                r2 = 1.0 - (ss_res / ss_tot)
                p_mean = sum_p_all / total_px_all
                cov_pt = (sum_tp_all - total_px_all * p_mean * t_mean)
                var_p = max(sum_p2_all - total_px_all * (p_mean ** 2), 1e-12)
                var_t = max(sum_t2_all - total_px_all * (t_mean ** 2), 1e-12)
                corr = cov_pt / math.sqrt(var_p * var_t) if var_p > 0 and var_t > 0 else float('nan')
            else:
                mae = rmse = r2 = corr = float('nan')

            bar.set_postfix({
                'L': f"{meter_loss / max(1, n_batches):.4f}",
                'MAE(L_final)': f"{sum_lfinal / max(1, n_batches):.4f}",
                'MAE(L_res)': f"{sum_lres / max(1, n_batches):.4f}",
                'CorrL': f"{sum_lcorr / max(1, n_batches):.4f}",  # NEW
                'MAE': f"{mae:.4f}",
                'RMSE': f"{rmse:.4f}",
                'Corr': f"{corr:.4f}",
            })

        # flush remaining grads
        if train and getattr(self, '_accum_i', 0) % self.accum_steps != 0:
            self.scaler.unscale_(self.opt)
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            self.ema.update(self.model)
            self._accum_i = 0

        meter = dict(
            loss=meter_loss / max(1, n_batches),
            L_final=sum_lfinal / max(1, n_batches),
            L_res=sum_lres / max(1, n_batches),
            L_corr=sum_lcorr / max(1, n_batches),  # NEW
        )

        if total_px_all > 0:
            meter['MAE'] = sum_abs_all / total_px_all
            meter['RMSE'] = math.sqrt(sum_se_all / total_px_all)
            meter['Bias'] = sum_e_all / total_px_all

            t_mean = sum_t_all / total_px_all
            ss_tot = max(sum_t2_all - total_px_all * (t_mean ** 2), 1e-12)
            meter['R2'] = 1.0 - (sum_se_all / ss_tot)

            p_mean = sum_p_all / total_px_all
            cov_pt = (sum_tp_all - total_px_all * p_mean * t_mean)
            var_p = max(sum_p2_all - total_px_all * (p_mean ** 2), 1e-12)
            var_t = max(sum_t2_all - total_px_all * (t_mean ** 2), 1e-12)
            meter['Corr'] = cov_pt / math.sqrt(var_p * var_t) if var_p > 0 and var_t > 0 else float('nan')
        else:
            for k in ['MAE', 'RMSE', 'Bias', 'R2', 'Corr']:
                meter[k] = float('nan')

        # ---- also report per-channel metrics (if available) ----
        # naming: C=3 -> H/M/L, otherwise C0/C1/...
        if ch_total_px is not None:
            names = ['H', 'M', 'L'] if len(ch_total_px) == 3 else [f"C{i}" for i in range(len(ch_total_px))]
            for i, nm in enumerate(names):
                if ch_total_px[i] > 0:
                    mae_i = ch_sum_abs[i] / ch_total_px[i]
                    rmse_i = math.sqrt(ch_sum_se[i] / ch_total_px[i])

                    t_mean_i = ch_sum_t[i] / ch_total_px[i]
                    p_mean_i = ch_sum_p[i] / ch_total_px[i]
                    cov_pt_i = (ch_sum_tp[i] - ch_total_px[i] * p_mean_i * t_mean_i)
                    var_p_i = max(ch_sum_p2[i] - ch_total_px[i] * (p_mean_i ** 2), 1e-12)
                    var_t_i = max(ch_sum_t2[i] - ch_total_px[i] * (t_mean_i ** 2), 1e-12)
                    corr_i = cov_pt_i / math.sqrt(var_p_i * var_t_i) if var_p_i > 0 and var_t_i > 0 else float('nan')

                    meter[f"MAE_{nm}"] = mae_i
                    meter[f"RMSE_{nm}"] = rmse_i
                    meter[f"Corr_{nm}"] = corr_i
                else:
                    meter[f"MAE_{nm}"] = float('nan')
                    meter[f"RMSE_{nm}"] = float('nan')
                    meter[f"Corr_{nm}"] = float('nan')

        # ---- checkpoint on validation only: minimize val MAE ----
        min_delta = float(self.cfg["train"].get("early_stop_min_delta", 0.0))
        if (not train) and (meter.get('MAE', float('inf')) < self.best_val_mae - min_delta):
            self.best_val_mae = float(meter['MAE'])
            workdir = self.cfg['paths']['workdir']
            os.makedirs(workdir, exist_ok=True)

            ckpt_raw = os.path.join(workdir, 'best.pt')
            torch.save({'model': self.model.state_dict(), 'val_mae': self.best_val_mae, 'cfg': self.cfg}, ckpt_raw)

            ckpt_ema = os.path.join(workdir, 'best_ema.pt')
            self.ema.apply_to(self.model)
            torch.save({'model': self.model.state_dict(), 'val_mae': self.best_val_mae, 'cfg': self.cfg}, ckpt_ema)
            self.ema.restore(self.model)

            print(f"[CKPT] saved best (val MAE={self.best_val_mae:.6f}) raw -> {ckpt_raw}")
            print(f"[CKPT] saved best (val MAE={self.best_val_mae:.6f}) ema -> {ckpt_ema}")

        if not train:
            self.ema.restore(self.model)

        return meter


    def _make_starts(self, full_len: int, patch: int, stride: int):
        if full_len <= patch:
            return [0]
        xs = list(range(0, full_len - patch + 1, stride))
        if xs[-1] != full_len - patch:
            xs.append(full_len - patch)
        return xs
    def _get_hour_from_name(self, path_or_name: str):
        name = os.path.splitext(os.path.basename(path_or_name))[0]
        m10 = re.search(r"(\d{10})", name)
        if m10:
            hh = int(m10.group(1)[-2:])
            return hh, m10.group(1)
        m8h2 = re.search(r"(\d{8})(\d{2})", name)
        if m8h2:
            stamp = m8h2.group(1) + m8h2.group(2)
            hh = int(m8h2.group(2))
            return hh, stamp
        return 0, name
    @torch.no_grad()
    def predict_full_image_no_save(self, eh_path: str, em_path: str, el_path: str):
        """
        整图滑窗推理，但不写 tif。
        返回:
            pred_full: np.ndarray, shape = [C, H, W], 值域 [0,1]
        目前按你现在三通道残差训练逻辑实现：baseline = [Eh, Em, El]
        """
        eh, prof_h = safe_read_tif(eh_path)
        em, prof_m = safe_read_tif(em_path)
        el, prof_l = safe_read_tif(el_path)

        assert_same_grid(prof_h, prof_m, "ERA_H", "ERA_M")
        assert_same_grid(prof_h, prof_l, "ERA_H", "ERA_L")

        eh = np.clip(eh, 0.0, 1.0).astype(np.float32)
        em = np.clip(em, 0.0, 1.0).astype(np.float32)
        el = np.clip(el, 0.0, 1.0).astype(np.float32)

        H, W = eh.shape
        patch = int(self.cfg["train"]["patch"])
        stride = int(self.cfg["train"]["stride"])

        # 你的当前工程是 3输入3输出
        out_ch = int(self.cfg["model"].get("out_channels", 1))
        if out_ch != 3:
            raise NotImplementedError("当前这版 hourly 验证代码按 3 通道输出实现；你现在的配置也确实是 3 通道。")

        # 是否需要时间编码（兼容 in_channels=5 的情况）
        in_ch = int(self.cfg["model"].get("in_channels", 3))
        hh, _ = self._get_hour_from_name(eh_path)
        ang = 2.0 * math.pi * (hh / 24.0)
        sin_h = np.float32(math.sin(ang))
        cos_h = np.float32(math.cos(ang))

        # baseline = ERA 三层本身（与你训练一致）
        baseline_full = np.stack([eh, em, el], axis=0).astype(np.float32)

        pred_sum = np.zeros((out_ch, H, W), dtype=np.float32)
        pred_cnt = np.zeros((1, H, W), dtype=np.float32)

        ys = self._make_starts(H, patch, stride)
        xs = self._make_starts(W, patch, stride)

        self.model.eval()

        for y0 in ys:
            for x0 in xs:
                eh_p = eh[y0:y0+patch, x0:x0+patch]
                em_p = em[y0:y0+patch, x0:x0+patch]
                el_p = el[y0:y0+patch, x0:x0+patch]

                b_p = baseline_full[:, y0:y0+patch, x0:x0+patch]  # [3,p,p]

                if in_ch == 5:
                    sin_map = np.full_like(eh_p, sin_h, dtype=np.float32)
                    cos_map = np.full_like(eh_p, cos_h, dtype=np.float32)
                    x_np = np.stack([eh_p, em_p, el_p, sin_map, cos_map], axis=0)
                else:
                    x_np = np.stack([eh_p, em_p, el_p], axis=0)

                x_t = torch.from_numpy(x_np[None, ...]).to(self.device, non_blocking=True)   # [1,Cin,p,p]
                b_t = torch.from_numpy(b_p[None, ...]).to(self.device, non_blocking=True)    # [1,3,p,p]

                with autocast_ctx(self.device):
                    logits_list = self.model(x_t)
                    if isinstance(logits_list, (list, tuple)):
                        logits_main = logits_list[0]
                    else:
                        logits_main = logits_list

                    final_hat, _ = residual_to_final(
                        logits_main, b_t,
                        res_limit=self.res_limit,
                        use_tanh=self.use_tanh
                    )

                pred_patch = final_hat[0].detach().float().cpu().numpy()   # [3,p,p]
                pred_sum[:, y0:y0+patch, x0:x0+patch] += pred_patch
                pred_cnt[:, y0:y0+patch, x0:x0+patch] += 1.0

        pred_full = pred_sum / np.maximum(pred_cnt, 1e-6)
        pred_full = np.clip(pred_full, 0.0, 1.0).astype(np.float32)
        return pred_full
    def _hourly_metrics_from_pairs(self, y_true_pct, y_pred_pct):
        y_true = np.asarray(y_true_pct, dtype=np.float64)
        y_pred = np.asarray(y_pred_pct, dtype=np.float64)

        m = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true = y_true[m]
        y_pred = y_pred[m]

        if y_true.size == 0:
            return {
                "n_hours": 0,
                "R": float("nan"),
                "MAE": float("nan"),
                "RMSE": float("nan"),
                "Bias": float("nan"),
            }

        diff = y_pred - y_true
        mae = float(np.mean(np.abs(diff)))
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        bias = float(np.mean(diff))

        if np.std(y_true) == 0 or np.std(y_pred) == 0:
            r = float("nan")
        else:
            r = float(np.corrcoef(y_true, y_pred)[0, 1])

        return {
            "n_hours": int(y_true.size),
            "R": r,
            "MAE": mae,
            "RMSE": rmse,
            "Bias": bias,
        }
    @torch.no_grad()
    def evaluate_hourly_best_on_split(self, split: str = "test"):
        """
        对 best_ema.pt 已加载后的模型做一次整图逐小时平均验证，不生成 tif。
        split: "test" 或 "val"
        输出：
          1) workdir/hourly_<split>_means.csv
          2) workdir/hourly_<split>_summary.json
        """
        if split.lower() == "test":
            files = self.te_files
        elif split.lower() == "val":
            files = self.va_files
        else:
            raise ValueError(f"Unsupported split={split}, expect 'test' or 'val'.")

        n = len(files["mh"])
        if n == 0:
            print(f"[Hourly-{split}] no samples.")
            return None

        rows = []

        for i in tqdm(range(n), desc=f"Hourly-{split}"):
            eh_path = files["eh"][i]
            em_path = files["em"][i]
            el_path = files["el"][i]

            mh_path = files["mh"][i]
            mm_path = files["mm"][i]
            ml_path = files["ml"][i]

            # 1) 内存整图推理
            pred = self.predict_full_image_no_save(eh_path, em_path, el_path)   # [3,H,W]

            # 2) 读 MODIS 真值
            mod_h, prof_h = safe_read_tif(mh_path)
            mod_m, prof_m = safe_read_tif(mm_path)
            mod_l, prof_l = safe_read_tif(ml_path)

            assert_same_grid(prof_h, prof_m, "MODIS_H", "MODIS_M")
            assert_same_grid(prof_h, prof_l, "MODIS_H", "MODIS_L")

            mod_h = np.clip(mod_h, 0.0, 1.0).astype(np.float32)
            mod_m = np.clip(mod_m, 0.0, 1.0).astype(np.float32)
            mod_l = np.clip(mod_l, 0.0, 1.0).astype(np.float32)

            stamp_h, stamp = self._get_hour_from_name(mh_path)

            # 3) 以 MODIS 有效像元为准逐层统计
            channels = [
                ("H", mod_h, pred[0]),
                ("M", mod_m, pred[1]),
                ("L", mod_l, pred[2]),
            ]

            row = {
                "hour": stamp,
            }

            for nm, mod_arr, pred_arr in channels:
                mask = np.isfinite(mod_arr) & np.isfinite(pred_arr)
                n_pairs = int(np.count_nonzero(mask))

                if n_pairs > 0:
                    mod_mean = float(np.nanmean(mod_arr[mask]) * 100.0)
                    pred_mean = float(np.nanmean(pred_arr[mask]) * 100.0)
                else:
                    mod_mean = float("nan")
                    pred_mean = float("nan")

                row[f"modis_{nm}_pct"] = mod_mean
                row[f"pred_{nm}_pct"] = pred_mean
                row[f"n_pairs_{nm}"] = n_pairs

            rows.append(row)

        # ===== 保存逐小时均值表 =====
        workdir = self.cfg["paths"]["workdir"]
        os.makedirs(workdir, exist_ok=True)

        csv_path = os.path.join(workdir, f"hourly_{split}_means.csv")
        fieldnames = [
            "hour",
            "modis_H_pct", "pred_H_pct", "n_pairs_H",
            "modis_M_pct", "pred_M_pct", "n_pairs_M",
            "modis_L_pct", "pred_L_pct", "n_pairs_L",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)

        # ===== 汇总指标 =====
        summary = {}
        for nm in ["H", "M", "L"]:
            y_true = [r[f"modis_{nm}_pct"] for r in rows]
            y_pred = [r[f"pred_{nm}_pct"] for r in rows]
            summary[nm] = self._hourly_metrics_from_pairs(y_true, y_pred)

        json_path = os.path.join(workdir, f"hourly_{split}_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"[Hourly-{split}] saved means -> {csv_path}")
        print(f"[Hourly-{split}] saved summary -> {json_path}")
        print(f"[Hourly-{split}] metrics -> {summary}")
        return summary



    def fit(self):
        history = []
        patience = int(self.cfg['train'].get('early_stop_patience', 20))
        bad = 0
        best_val_mae = float('inf')

        for ep in range(1, self.cfg['train']['epochs'] + 1):
            tr = self.one_epoch(True, ep)
            va = self.one_epoch(False, ep)
            self.lr_scheduler.step()

            row = {'epoch': ep, 'train': tr, 'valid': va}
            history.append(row)

            os.makedirs(self.cfg['paths']['workdir'], exist_ok=True)
            with open(os.path.join(self.cfg['paths']['workdir'], 'history.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            # ---- NEW: print a compact summary (including L_corr if present) ----
            def _g(d, k, default=float('nan')):
                v = d.get(k, default)
                try:
                    return float(v)
                except Exception:
                    return default

            print(
                f"[Epoch {ep:03d}] "
                f"Train: L={_g(tr, 'loss'):.4f} MAE={_g(tr, 'MAE'):.4f} Corr={_g(tr, 'Corr'):.4f} "
                f"Lcorr={_g(tr, 'L_corr'):.4f} | "
                f"Valid: L={_g(va, 'loss'):.4f} MAE={_g(va, 'MAE'):.4f} Corr={_g(va, 'Corr'):.4f} "
                f"Lcorr={_g(va, 'L_corr'):.4f}"
            )

            # EarlyStop: minimize val MAE
            vmae = float(va.get('MAE', float('inf')))
            min_delta = float(self.cfg["train"].get("early_stop_min_delta", 0.0))
            if vmae < best_val_mae - min_delta:
                best_val_mae = vmae
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    print(f"[EarlyStop] No val MAE improvement for {patience} epochs. Stop at epoch {ep}.")
                    break

        print('Best val MAE:', best_val_mae)

        # ---- final: evaluate test once (if exists) using best_ema.pt ----
        if self.te_dl is None:
            print("[Test] no test set (te_dl is None).")
            return

        ckpt_ema = os.path.join(self.cfg['paths']['workdir'], 'best_ema.pt')
        if not os.path.isfile(ckpt_ema):
            print(f"[Test] missing {ckpt_ema}, skip test.")
            return

        print("[Test] loading best_ema.pt and evaluating on test set once...")
        state = torch.load(ckpt_ema, map_location=self.device)
        self.model.load_state_dict(state['model'], strict=True)
        self.model.eval()

        # 1) 先保留原来的 patch-level test
        _old_va = self.va_dl
        self.va_dl = self.te_dl
        te = self.one_epoch(train=False, epoch=9999)
        self.va_dl = _old_va

        print("[Test] patch metrics:", te)

        # 2) 再做一次整图逐小时平均验证（不生成 tif）
        try:
            te_hourly = self.evaluate_hourly_best_on_split(split="test")
            print("[Test] hourly metrics:", te_hourly)
        except Exception as e:
            print(f"[Test] hourly evaluation failed: {repr(e)}")

    # ---- Optuna parts kept, but NOTE: objective should follow MAE now ----
    def fit_optuna(self, max_epochs: int = 25, trial=None):
        """
        建议：Optuna 目标改为最小化 val MAE（而不是最大化 corr）
        这里仍返回 best_val_mae
        """
        best_val_mae = float('inf')

        for ep in range(1, int(max_epochs) + 1):
            _ = self.one_epoch(True, ep)
            va = self.one_epoch(False, ep)
            self.lr_scheduler.step()

            val_mae = float(va.get('MAE', float('inf')))
            if val_mae < best_val_mae:
                best_val_mae = val_mae

            if trial is not None:
                trial.report(best_val_mae, step=ep)
                if trial.should_prune():
                    raise OptunaPruned(f"Pruned at epoch {ep}, val_mae={best_val_mae:.6f}")

        return best_val_mae
