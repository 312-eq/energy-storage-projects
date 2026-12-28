# -*- coding: utf-8 -*-
"""画“储能容量 vs 出力波动”曲线并标出拐点。

默认读 results/storage_curve.csv（合成数据 demo 的输出），也可以指向真实数据的同格式文件：

    python src/plot_storage_curve.py                       # demo 曲线 → results/storage_curve_demo.png
    python src/plot_storage_curve.py --csv results/real_curve.csv \
        --out results/storage_curve_real.png --label "Real data"

CSV 至少要有 capacity_kwh_per_kwp、std 两列（demo 的输出就是这个格式）。
图注请写清数据来源，别把 demo 和真实数据混在一张图上。
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from demo_synthetic import find_knee  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/storage_curve.csv")
    ap.add_argument("--out", default="results/storage_curve_demo.png")
    ap.add_argument("--label", default="Synthetic data (demo)")
    ap.add_argument("--knee", type=float, default=None, help="不填则按 find_knee 自动判")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    knee = args.knee if args.knee is not None else find_knee(df.to_dict("records"))
    reduction_pct = 100.0 * df["reduction_vs_no_storage"]

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.plot(df["capacity_kwh_per_kwp"], reduction_pct, "o-", color="#1f77b4", lw=2, ms=4,
            label=args.label)
    ax.axvline(knee, color="#d62728", ls="--", lw=1.2)
    ax.annotate(f"knee = {knee:.2f} kWh/kWp",
                xy=(knee, reduction_pct.max() * 0.5),
                xytext=(knee + 0.15, reduction_pct.max() * 0.5),
                color="#d62728", fontsize=9, va="center")
    ax.set_xlabel("Storage capacity (kWh per kWp)")
    ax.set_ylabel("Output-fluctuation reduction vs no storage (%)")
    ax.set_title("Storage sizing curve: marginal gain flattens at the knee")
    ax.set_xlim(left=0)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out)
    print(f"knee {knee:.2f} kWh/kWp -> {args.out}")


if __name__ == "__main__":
    main()
