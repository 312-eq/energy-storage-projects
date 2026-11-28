# -*- coding: utf-8 -*-
"""MSD 计算与分段拟合（钠离子固态电解质项目的核心后处理）。

设计要点（对应旧脚本修掉的三类缺陷）：
1. MSD 未展开 —— 这里强制做多时间原点平均，并把 lags 全量返回；
2. 拟合时间硬编码 —— 拟合窗口由输入参数决定，并用 log-log 斜率自动判段；
3. 电导率缺 z² —— 换算在 conductivity.py，显式带 z。

所有函数只依赖 numpy，可在没有 ASE/MACE 的机器上单测（见 tests/）。
"""
from __future__ import annotations

import numpy as np


def compute_msd(positions: np.ndarray, atom_indices=None, max_lag: int | None = None):
    """多时间原点 MSD。

    positions: (n_frames, n_atoms, 3)，单位 Å
    返回 (lags, msd)，lags 单位 frame，msd 单位 Å²
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("positions 必须是 (n_frames, n_atoms, 3)")
    if atom_indices is not None:
        positions = positions[:, np.asarray(atom_indices, dtype=int), :]

    n_frames = positions.shape[0]
    if max_lag is None:
        max_lag = n_frames // 2
    max_lag = min(max_lag, n_frames - 1)

    lags = np.arange(1, max_lag + 1)
    msd = np.empty(max_lag, dtype=float)
    for i, lag in enumerate(lags):
        # 所有起点都参与平均：展开旧脚本只取首帧的缺陷
        diff = positions[lag:] - positions[:-lag]
        msd[i] = np.mean(np.sum(diff * diff, axis=2))
    return lags, msd


def loglog_slope(lags: np.ndarray, msd: np.ndarray) -> np.ndarray:
    """局部 log-log 斜率，用于区分弹道段（≈2）与扩散段（≈1）。"""
    lags = np.asarray(lags, dtype=float)
    msd = np.asarray(msd, dtype=float)
    mask = (lags > 0) & (msd > 0)
    slope = np.full(lags.shape, np.nan)
    if mask.sum() < 3:
        return slope
    slope[mask] = np.gradient(np.log(msd[mask]), np.log(lags[mask]))
    return slope


def fit_diffusion(lags: np.ndarray, msd: np.ndarray, t_start: int, t_end: int, dt_ps: float):
    """在 [t_start, t_end] 窗口内拟合 MSD = 6 D t + b（3D）。

    dt_ps: 每帧对应的时间（ps）
    返回 dict(d_m2s, d_ang2ps, r2, intercept, n_points)
    """
    lags = np.asarray(lags, dtype=float)
    msd = np.asarray(msd, dtype=float)
    sel = (lags >= t_start) & (lags <= t_end)
    if sel.sum() < 3:
        raise ValueError("拟合窗口内点数不足 3 个，检查 t_start / t_end")

    t_ps = lags[sel] * dt_ps
    y = msd[sel]
    slope, intercept = np.polyfit(t_ps, y, 1)

    pred = slope * t_ps + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    # MSD = 6 D t（Å² / ps）→ D 单位 Å²/ps；1 Å²/ps = 1e-8 m²/s
    d_ang2ps = slope / 6.0
    d_m2s = d_ang2ps * 1e-8

    return {
        "d_m2s": d_m2s,
        "d_ang2ps": d_ang2ps,
        "r2": r2,
        "intercept_ang2": float(intercept),
        "n_points": int(sel.sum()),
    }


def auto_pick_diffusion_window(lags: np.ndarray, msd: np.ndarray, min_points: int = 8,
                               band=(0.85, 1.30)):
    """用 log-log 斜率自动挑扩散段窗口。

    做法：取斜率落在 band 内、且位于轨迹后 80% 的点，挑最长连续段；
    如果最长段太短，就退化成“最后一个合格点到末尾”的窗口（真实数据常有噪声）。
    """
    slope = loglog_slope(lags, msd)
    n = len(lags)
    ok = np.where((slope >= band[0]) & (slope <= band[1]))[0]
    ok = ok[ok >= max(2, int(0.2 * n))]  # 忽略开头的弹道段
    if ok.size < 3:
        raise ValueError("找不到扩散段，检查轨迹长度、dt 或体系（斜率带 %.2f–%.2f）" % band)
    groups = np.split(ok, np.where(np.diff(ok) != 1)[0] + 1)
    longest = max(groups, key=len)
    if longest.size < min_points:
        longest = ok  # 噪声大时退让：用全部合格点
    return int(lags[longest[0]]), int(lags[longest[-1]])


def acceptance_check(d_m2s: float, r2: float, slope_ballistic: float, slope_diffusive: float,
                     d_target_order: float = 1e-11, r2_window=(0.95, 0.995)):
    """项目里固化的验收判据，返回 (是否通过, 逐项说明)。"""
    items = []
    d_order = 10 ** np.floor(np.log10(abs(d_m2s)))
    items.append(("D 落在 %.0e 量级" % d_target_order, d_order == d_target_order, "%.3e" % d_m2s))
    items.append(("R² 在 %.2f–%.2f" % r2_window, r2_window[0] <= r2 <= r2_window[1], "%.4f" % r2))
    items.append(("弹道段斜率≈2", abs(slope_ballistic - 2.0) < 0.4, "%.2f" % slope_ballistic))
    items.append(("扩散段斜率≈1", abs(slope_diffusive - 1.0) < 0.3, "%.2f" % slope_diffusive))
    return all(ok for _, ok, _ in items), items
