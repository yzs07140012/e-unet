# losses.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import torch
import torch.nn.functional as F


def mae_masked(pred01, target01, mask):
    """
    【主回归损失：MAE】

    数学含义：
        MAE = mean(|pred - target|)

    在本模型中的作用：
        - 这是“标准回归模型”的核心损失
        - 直接约束：预测值 pred 必须在数值上接近真值 target
        - 对应你学到的最常见回归损失（L1）

    为什么适合这里：
        - 云量是连续变量（0~1）
        - MAE 对异常值更稳健
        - 在残差模型中：
              当 y = baseline 时，最优解自然是 residual = 0
              不需要任何额外规则

    参数说明：
        pred01   : 网络输出的最终预测 (N,1,H,W)，范围期望在 [0,1]
        target01: MODIS 真值 (N,1,H,W)，范围 [0,1]
        mask     : 有效像元掩膜 (N,1,H,W)，1 表示有效，0 表示无效
    """
    m = (mask > 0.5)
    if m.sum() == 0:
        # 没有有效像元时，返回 0，避免 nan
        return pred01.new_tensor(0.0, requires_grad=True)

    # 安全处理：防止 nan，保证范围
    p = pred01.clamp(0, 1)
    y = torch.nan_to_num(target01, nan=0.0).clamp(0, 1)

    # 只在有效像元上计算 MAE
    return torch.mean(torch.abs(p[m] - y[m]))

def corr_loss_masked(pred01, target01, mask, eps=1e-6):
    """
    Corr 辅助损失（masked Pearson correlation）
    返回：1 - corr （最小化等价于最大化 corr）
    - pred01/target01: (N,C,H,W) 或 (N,1,H,W)
    - mask:            (N,C,H,W) 或 (N,1,H,W)，>0.5 为有效
    说明：
    - Corr 对“整体线性一致性”敏感，能帮助提升相关性指标
    - 但它不约束绝对幅度，所以必须和 MAE 搭配
    """
    m = (mask > 0.5)
    if m.sum() < 2:
        return pred01.new_tensor(0.0, requires_grad=True)

    p = torch.nan_to_num(pred01, nan=0.0).clamp(0, 1)[m]
    t = torch.nan_to_num(target01, nan=0.0).clamp(0, 1)[m]

    p = p - p.mean()
    t = t - t.mean()

    num = torch.sum(p * t)
    den = torch.sqrt(torch.sum(p * p) * torch.sum(t * t) + eps)
    corr = num / den
    return 1.0 - corr

def residual_supervision_loss(res_hat, res_gt, mask):
    """
    【残差监督损失：Residual Learning 的关键】

    数学含义：
        res_hat ≈ res_gt
        其中：
            res_hat = 网络预测的残差
            res_gt  = (target - baseline)

    在本模型中的作用：
        - 明确告诉网络：你学习的不是“任意修正量”
        - 而是：真实差值 (y - baseline)
        - 这是把你的模型从
              “带 baseline 的普通回归”
          变成
              “真正的残差模型”
          的关键一步

    为什么必须有它：
        - 如果没有这一项：
              网络只要 final ≈ y 就行
              residual 本身可以乱动
        - 有了它：
              residual 的物理意义被固定为“差值”

    使用 MAE 的原因：
        - 与主回归损失一致
        - 稳定、可解释
        - 残差本身允许正负，不做 clamp

    参数说明：
        res_hat : 网络输出的残差 (N,1,H,W)
        res_gt  : 真值残差 = (y - baseline) (N,1,H,W)
        mask    : 有效像元掩膜
    """
    m = (mask > 0.5)
    if m.sum() == 0:
        return res_hat.new_tensor(0.0, requires_grad=True)

    # 残差允许为负，不 clamp
    rh = torch.nan_to_num(res_hat, nan=0.0)
    rg = torch.nan_to_num(res_gt,  nan=0.0)

    # 在有效像元上计算残差 MAE
    return torch.mean(torch.abs(rh[m] - rg[m]))


def residual_to_final(logits_res, baseline, res_limit=0.6, use_tanh=True):
    """
    【残差合成函数：从 residual → final prediction】

    数学形式：
        residual = f(logits_res)
        final    = clamp(baseline + residual, 0, 1)

    在模型中的角色：
        - 定义了你的建模假设：
              y ≈ baseline + residual
        - 网络并不直接预测 y
        - 而是预测“需要修正 baseline 多少”

    具体设计说明：
        1) logits_res 是网络的原始输出（不受约束）
        2) 使用 tanh + res_limit：
              - 控制残差幅度
              - 防止训练初期发散
        3) 最后 clamp 到 [0,1]：
              - 符合云量物理范围

    为什么保留它：
        - 训练和推理必须完全一致
        - 它是你整个“残差模型”的结构核心

    参数说明：
        logits_res : 网络输出的残差 logits (N,1,H,W)
        baseline   : OLS 线性组合得到的 baseline (N,1,H,W)
        res_limit  : 残差最大幅度（经验上 < 1）
        use_tanh   : 是否用 tanh 限幅（推荐 True）

    返回：
        final : 最终预测云量 (N,1,H,W)
        res   : 实际使用的残差 (N,1,H,W)
    """
    if use_tanh:
        # 使用 tanh 限制残差范围，训练更稳定
        res = res_limit * torch.tanh(logits_res)
    else:
        # 直接裁剪（不推荐初期使用）
        res = torch.clamp(logits_res, -res_limit, res_limit)

    # 合成最终预测，并保证物理范围
    final = torch.clamp(baseline + res, 0.0, 1.0)
    return final, res
