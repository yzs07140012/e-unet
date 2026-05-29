# config.py
# -*- coding: utf-8 -*-

import os

NODATA_VAL = -9999.0

CONFIG = {
    "paths": {
        "era_h_dir": r"F:\ERA5\huadong\High",
        "era_m_dir": r"F:\ERA5\huadong\Medium",
        "era_l_dir": r"F:\ERA5\huadong\Low",
        "mod_h_dir": r"G:\MODIS\ctp_test\cc\high",
        "mod_m_dir": r"G:\MODIS\ctp_test\cc\mid",
        "mod_l_dir": r"G:\MODIS\ctp_test\cc\low",
        "workdir":   r"F:\FSZXSZL\fj\huadong\cloud_3tongdao\compare\unet1\test60",
        "save_dir":  r"F:\FSZXSZL\fj\huadong\cloud_3tongdao\compare\unet1\correct60",
        # "era_h_dir": r"F:\FSZXSZL\fj\huadong\cloud_3tongdao\correct5_5km\H",
        # "era_m_dir": r"F:\FSZXSZL\fj\huadong\cloud_3tongdao\correct5_5km\M",
        # "era_l_dir": r"F:\FSZXSZL\fj\huadong\cloud_3tongdao\correct5_5km\L",
        # "mod_h_dir": r"G:\MODIS\ctp_test\cc_5\high",
        # "mod_m_dir": r"G:\MODIS\ctp_test\cc_5\mid",
        # "mod_l_dir": r"G:\MODIS\ctp_test\cc_5\low",
        # "workdir": r"F:\FSZXSZL\fj\huadong\cloud5km\test",
        # "save_dir": r"F:\FSZXSZL\fj\huadong\cloud5km\correct",
    },

    "switch": {
        "do_train": True,
        "do_infer": False,
    },

    "model": {
        "arch": "unet",  # 可选: "eunet" 或 "unet"
        "in_channels": 3,
        "out_channels": 3,  # ✅ 新增：输出三通道 H/M/L
        "base_ch": 32,
        "use_rdcb_stem": True,
        "use_rdcb_bottleneck": True,
        "use_hybrid_attn": True,
        "num_scales": 4,
        "dropout_p": 0.1,
        "attn_reduction": 16,
    },

    "train": {
        # ----- training control -----
        "epochs": 300,
        "batch_size": 16,
        "workers": 4,
        "seed": 60,#42，3407，114514，4396

        # ----- patch sampling -----
        "patch": 128,
        "stride": 64,

        # ----- split by day -----
        # 注意：train.py 里是按“天”分组切分，不是按样本随机切
        "time_split": False,
        "train_ratio": 0.7,
        "val_ratio": 0.2,
        "test_ratio": 0.1,

        # ----- optimizer -----
        "lr": 5e-4,
        "weight_decay": 5e-5,

        # ----- DS heads -----
        "ds_weights": [1.0, 0.12, 0.05, 0.02],

        # ----- dataloader -----
        "pin_memory": True,
        "persistent_workers": True,

        # ----- augment (train only) -----
        "hflip_p": 0.5,
        "vflip_p": 0.5,
        "rot90_p": 0.5,
        "affine_p": 0.1,
        "affine_scale": 0.04,
        "affine_shift": 0.015,
        "noise_p": 0.1,
        "noise_sigma": 0.015,
        "cutout_p": 0.05,
        "cutout_box": [32, 64],

        # ----- valid-pixel threshold -----
        "min_valid_ratio": 0.02,
        "min_valid_pixels": 1024,

        # ----- residual model constraint -----
        "res_limit": 0.6,
        "res_use_tanh": True,

        # ----- loss weights (NEW) -----
        # total = MAE(final,y) + lambda_res * MAE(residual, y-baseline)
        "lambda_res": 0.75,
        "lambda_corr": 0.05,

        # ----- lr schedule -----
        "warmup_epochs": 3,
        "peak_mul": 1.6,
        "eta_min_ratio": 0.5,

        # ----- training stability -----
        "early_stop_patience": 60,   # 现在以 val MAE 为准早停
        "early_stop_min_delta": 2e-4,
        "accum_steps": 1,
    },

    "infer": {
        "patch": 128,
        "stride": 64,
        "batch_mode": True,
        "tukey_alpha": None,
        "inner_ratio": None,

        "out_subdirs": ["H", "M", "L"],  # 可选：用于统一命名

        "ols_weights": None,  # 仅在 out_channels=1 时使用

        "do_refine": False,
        "res_limit": 0.6,
        "res_use_tanh": True,

    },

    "tune": {
        # 如果你还用 optuna：现在目标应该是 "mae"（最小化），不是 corr
        "optimize": "mae",
        "tune_epochs": 30
    }
}

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
