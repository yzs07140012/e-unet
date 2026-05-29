# config_optuna_best.py
from config import CONFIG as _BASE
import copy

CONFIG = copy.deepcopy(_BASE)

# ===== Optuna best params =====
CONFIG["train"].update({
    "lr": 0.0008330663841292623,
    "weight_decay": 3.396736778160164e-05,
    "res_limit": 0.564829587557246,
    "lambda_res": 0.45530385799973266,
    "warmup_epochs": 3,
    "eta_min_ratio": 0.12935912566903784,
    "peak_mul": 1.4084116923186902,   # 你的调度若用得到就保留
})

CONFIG["model"].update({
    "dropout_p": 0.05
})

