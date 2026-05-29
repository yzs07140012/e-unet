# tune_train_optuna.py
# -*- coding: utf-8 -*-

import os
import copy
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

from trainer import TrainerResidual, OptunaPruned
from config import CONFIG  # 基线 config（不要用 optuna_best）


def objective(trial: optuna.Trial):
    cfg = copy.deepcopy(CONFIG)

    # ---- lock channels for safety ----
    cfg["model"]["in_channels"] = int(cfg["model"].get("in_channels", 3))
    cfg["model"]["out_channels"] = int(cfg["model"].get("out_channels", 3))  # 你当前 3 输出就写 3

    # ===== 目标：现在以 MAE 为主（与你新 loss/early-stop 一致）=====
    # 允许：cfg["tune"]["optimize"] = "mae" or "corr"
    optimize = cfg.get("tune", {}).get("optimize", "mae").lower()
    assert optimize in ("mae", "corr"), f"cfg['tune']['optimize'] must be 'mae' or 'corr', got {optimize}"

    # ===== 为每个 trial 分配独立 workdir（Windows 安全）=====
    base_workdir = cfg["paths"]["workdir"]
    trial_workdir = os.path.join(base_workdir, f"optuna_trial_{trial.number:04d}")
    cfg["paths"]["workdir"] = trial_workdir
    os.makedirs(cfg["paths"]["workdir"], exist_ok=True)

    # ===== 搜索空间（更贴合你当前已验证的有效区域）=====

    # lr：你已经验证 5e-4 好于 3e-4，所以必须把上限抬高
    cfg["train"]["lr"] = trial.suggest_float("lr", 1e-4, 1e-3, log=True)

    cfg["train"]["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 2e-4, log=True)

    # residual constraint：缩窄范围，提高搜索效率
    cfg["train"]["res_limit"] = trial.suggest_float("res_limit", 0.55, 0.80)
    cfg["train"]["res_use_tanh"] = True

    # residual supervision：缩窄到更常见有效区间
    cfg["train"]["lambda_res"] = trial.suggest_float("lambda_res", 0.4, 1.4)

    # dropout：可用 categorical 提高效率（可选）
    cfg["model"]["dropout_p"] = trial.suggest_categorical("dropout_p", [0.0, 0.05, 0.10, 0.15])

    # lr schedule：把 peak_mul 纳入搜索，并把 eta_min_ratio 下限放开
    cfg["train"]["warmup_epochs"] = trial.suggest_int("warmup_epochs", 1, 3)
    cfg["train"]["peak_mul"] = trial.suggest_float("peak_mul", 1.15, 1.70)
    cfg["train"]["eta_min_ratio"] = trial.suggest_float("eta_min_ratio", 0.05, 0.30)


    # ===== 调参跑短训 =====
    tune_epochs = int(cfg.get("tune", {}).get("tune_epochs", 40))
    trainer = TrainerResidual(cfg)

    try:
        # 现在 trainer.fit_optuna() 返回 best_val_mae（你新 trainer 里我已改成这个）
        best_val_mae = trainer.fit_optuna(max_epochs=tune_epochs, trial=trial)
    except OptunaPruned:
        raise optuna.TrialPruned()

    # 为了事后分析：把 best_val_mae 存下来
    trial.set_user_attr("best_val_mae", float(best_val_mae))
    trial.set_user_attr("trial_workdir", trial_workdir)

    # 可选：如果你非常想看 corr，也可以从 history.jsonl 里读最后一条/最优条
    # 但这会增加 IO 和复杂度，这里先不做强依赖

    # ===== objective 返回值 =====
    if optimize == "mae":
        return float(best_val_mae)      # minimize
    else:
        # 如果你坚持用 corr 做目标，那就需要 trainer.fit_optuna() 改为返回 best_corr
        # 但这会与 MAE 主损失不一致，不建议。
        raise ValueError("optimize='corr' is not supported in MAE-residual setup. Use optimize='mae'.")


if __name__ == "__main__":
    base_workdir = CONFIG["paths"]["workdir"]
    os.makedirs(base_workdir, exist_ok=True)

    optimize = CONFIG.get("tune", {}).get("optimize", "mae").lower()
    assert optimize in ("mae", "corr")

    db_path = os.path.join(base_workdir, f"eunet_optuna_{optimize}.db")
    storage_url = f"sqlite:///{db_path}"

    # 现在推荐固定为 minimize（MAE）
    direction = "minimize" if optimize == "mae" else "minimize"

    study = optuna.create_study(
        direction=direction,
        sampler=TPESampler(seed=42, multivariate=True),
        pruner=MedianPruner(
            n_startup_trials=8,
            n_warmup_steps=5,
            interval_steps=1
        ),
        study_name=f"eunet_optuna_{optimize}",
        storage=storage_url,
        load_if_exists=True,
    )

    target_trials = 40
    done = len(study.trials)
    remain = max(0, target_trials - done)
    print(f"[Optuna] existing trials={done}, target={target_trials}, remaining={remain}")

    if remain > 0:
        study.optimize(objective, n_trials=remain, n_jobs=1)
    else:
        print("[Optuna] target reached, skip optimize()")

    print(f"\n===== Optuna Summary (optimize={optimize}) =====")
    print("Best Value:", study.best_value)
    print("Best Params:", study.best_params)

    bt = study.best_trial
    print("Best Trial Number:", bt.number)
    print("best_val_mae:", bt.user_attrs.get("best_val_mae"))
    print("workdir:", bt.user_attrs.get("trial_workdir"))
    print("ckpt:", os.path.join(str(bt.user_attrs.get("trial_workdir", "")), "best.pt"))
