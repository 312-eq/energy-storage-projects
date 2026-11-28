# -*- coding: utf-8 -*-
"""画 MSD 曲线与扩散段拟合图（论文/README 用）。

    python src/plot_msd.py --positions runs/300K/positions.npy --result runs/300K/result.json \
        --out results/msd_300K.png --dt-ps 0.01

两张子图：
  (a) log-log：看弹道段（斜率≈2）与扩散段（斜率≈1），叠参考斜率
  (b) 线性区：MSD 对 t 的拟合，标出 R² 与 D
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# SVG 里保留真正的文字元素（默认会把每个字符转成路径，文件大十几倍）
matplotlib.rcParams["svg.fonttype"] = "none"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msd import auto_pick_diffusion_window, compute_msd, fit_diffusion, loglog_slope  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", required=True, help="(n_frames, n_atoms, 3) 的 .npy")
    ap.add_argument("--result", default=None, help="run_md.py 输出的 result.json（可选）")
    ap.add_argument("--out", default="results/msd.png")
    ap.add_argument("--dt-ps", type=float, default=0.01, help="每帧时间（ps）")
    ap.add_argument("--max-lag", type=int, default=None, help="最大 lag（帧），默认取帧数一半")
    ap.add_argument("--subsample", type=int, default=1, help="画图时每隔几个点画一个（减小 SVG 体积）")
    ap.add_argument("--title", default="MSD of Na$^+$")
    ap.add_argument("--note", default="", help="图注里额外写一句话（例如“合成轨迹示意”）")
    args = ap.parse_args()

    positions = np.load(args.positions)
    lags, msd = compute_msd(positions, max_lag=args.max_lag)

    t0 = t1 = None
    d_m2s = r2 = None
    if args.result and os.path.exists(args.result):
        with open(args.result, "r", encoding="utf-8") as f:
            res = json.load(f)
        t0, t1 = res["fit_window_frames"]
        d_m2s = res["msd_fit"]["d_m2s"]
        r2 = res["msd_fit"]["r2"]
    if t0 is None:
        t0, t1 = auto_pick_diffusion_window(lags, msd)
        fit = fit_diffusion(lags, msd, t0, t1, args.dt_ps)
        d_m2s, r2 = fit["d_m2s"], fit["r2"]

    t_ps = lags * args.dt_ps
    slope = loglog_slope(lags, msd)
    step = max(1, args.subsample)
    lags_p, msd_p, t_p = lags[::step], msd[::step], t_ps[::step]

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=150)

    # (a) log-log
    ax = axes[0]
    ax.loglog(t_p, msd_p, "o", ms=2.2, color="#1f4e79", label="MSD (multi-origin)")
    guide_t = t_p[: max(2, len(t_p) // 6 + 1)]
    guide_y = msd_p[0] * (guide_t / t_p[0]) ** 2
    ax.loglog(guide_t, guide_y, "--", lw=0.9, color="#c00000", label="slope = 2 (ballistic)")
    fit_mask = (lags_p >= t0) & (lags_p <= t1)
    fit_t = t_p[fit_mask]
    if fit_t.size:
        ax.loglog(fit_t, msd_p[fit_mask][0] * (fit_t / fit_t[0]), ":",
                  lw=1.4, color="#548235", label="slope = 1 (diffusive)")
    ax.set_xlabel("t (ps)")
    ax.set_ylabel("MSD ($\\AA^2$)")
    ax.set_title("(a) log-log", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left")

    # (b) linear region
    ax = axes[1]
    mask = (lags_p >= t0) & (lags_p <= t1)
    ax.plot(t_p[mask], msd_p[mask], "o", ms=2.6, color="#1f4e79", label="diffusive window")
    k = np.polyfit(t_p[mask], msd_p[mask], 1)
    ax.plot(t_p[mask], np.polyval(k, t_p[mask]), "-", lw=1.2, color="#c00000",
            label="fit: MSD = 6Dt + b")
    ax.set_xlabel("t (ps)")
    ax.set_ylabel("MSD ($\\AA^2$)")
    ax.set_title("(b) linear fit", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax.text(0.03, 0.97,
            "D = %.3e m$^2$/s\nR$^2$ = %.4f\nframes %d-%d" % (d_m2s, r2, t0, t1),
            transform=ax.transAxes, fontsize=7, va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", lw=0.6))

    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    suptitle = args.title + (" | " + args.note if args.note else "")
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print("saved", args.out, "| median log-log slope (last 25%):",
          float(np.nanmedian(slope[-max(3, len(slope) // 4):])))


if __name__ == "__main__":
    main()
