# main.py
# -*- coding: utf-8 -*-

import os
import torch

from config import CONFIG
# from config_optuna_best import CONFIG

from utils_io import set_seed

from model import UNetRDCB_DS
from model_plain_unet import PlainUNet

from trainer import TrainerResidual
from infer import batch_infer_residual, infer_single_era_hml_residual


def main():
    cfg = CONFIG
    set_seed(cfg['train']['seed'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ===== Train =====
    if cfg['switch']['do_train']:
        os.makedirs(cfg['paths']['workdir'], exist_ok=True)
        trainer = TrainerResidual(cfg)
        trainer.fit()
        print('训练完成，优先使用：', os.path.join(cfg['paths']['workdir'], 'best_ema.pt'))

    # ===== Infer =====
    if cfg['switch']['do_infer']:
        ckpt_ema = os.path.join(cfg['paths']['workdir'], 'best_ema.pt')
        ckpt_raw = os.path.join(cfg['paths']['workdir'], 'best.pt')

        if os.path.exists(ckpt_ema):
            ckpt = ckpt_ema
            print('[Infer] Using EMA checkpoint:', ckpt)
        else:
            ckpt = ckpt_raw
            print('[Infer] EMA checkpoint not found, fallback to:', ckpt)

        assert os.path.exists(ckpt), f"未找到权重文件：{ckpt}（请先训练或放置权重）"

        out_ch = int(cfg['model'].get('out_channels', 1))  # 1 或 3

        arch = str(cfg['model'].get('arch', 'eunet')).lower()

        if arch == 'eunet':
            model = UNetRDCB_DS(
                in_ch=cfg['model']['in_channels'],
                out_ch=out_ch,
                base=cfg['model']['base_ch'],
                num_scales=cfg['model']['num_scales'],
                use_rdcb_stem=cfg['model']['use_rdcb_stem'],
                use_rdcb_bottleneck=cfg['model']['use_rdcb_bottleneck'],
                use_hybrid_attn=cfg['model']['use_hybrid_attn'],
                drop_p=cfg['model'].get('dropout_p', 0.1),
                reduction=cfg['model'].get('attn_reduction', 16)
            ).to(device)

        elif arch == 'unet':
            model = PlainUNet(
                in_ch=cfg['model']['in_channels'],
                out_ch=out_ch,
                base=cfg['model']['base_ch'],
                num_scales=cfg['model']['num_scales'],
                drop_p=cfg['model'].get('dropout_p', 0.1),
            ).to(device)

        else:
            raise ValueError(f"Unknown model arch: {arch}")

        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state.get('model', state), strict=True)
        model.eval()

        # ===== keep train/infer consistent =====
        res_limit = float(cfg['infer'].get('res_limit', cfg['train'].get('res_limit', 0.6)))
        use_tanh = bool(cfg['infer'].get('res_use_tanh', cfg['train'].get('res_use_tanh', True)))
        do_refine = bool(cfg['infer'].get('do_refine', True))

        # ===== baseline weights only for out_ch==1 (legacy) =====
        if out_ch == 1:
            ols_w = cfg['infer'].get('ols_weights', None)
            if ols_w is None or len(ols_w) != 3:
                raise ValueError("ols_weights must be provided when out_channels=1")
            ols_weights = tuple(float(x) for x in ols_w)
        else:
            ols_weights = None

        if cfg['infer']['batch_mode']:
            batch_infer_residual(
                model, device,
                cfg['paths']['era_h_dir'], cfg['paths']['era_m_dir'], cfg['paths']['era_l_dir'],
                cfg['paths']['save_dir'],
                patch=int(cfg['infer']['patch']),
                stride=int(cfg['infer']['stride']),
                res_limit=res_limit,
                use_tanh=use_tanh,
                ols_weights=ols_weights,   # out_ch==3 时为 None，infer 内部应忽略
                do_refine=do_refine,
            )
        else:
            import glob

            def _first(dir_):
                arr = sorted(glob.glob(os.path.join(dir_, '*.tif')))
                assert len(arr) > 0, f"{dir_} 无 .tif 文件"
                return arr[0]

            Eh = _first(cfg['paths']['era_h_dir'])
            Em = _first(cfg['paths']['era_m_dir'])
            El = _first(cfg['paths']['era_l_dir'])

            save_prefix = os.path.join(cfg['paths']['save_dir'], os.path.splitext(os.path.basename(Eh))[0])

            infer_single_era_hml_residual(
                model, device, Eh, Em, El, save_prefix,
                int(cfg['infer']['patch']), int(cfg['infer']['stride']),
                res_limit=res_limit,
                use_tanh=use_tanh,
                ols_weights=ols_weights,
                do_refine=do_refine,
            )
            print('单时次推理完成 ->', save_prefix)


if __name__ == "__main__":
    main()
