# -*- coding: utf-8 -*-
"""02 的流程自检：验证合成数据、事前特征、储能仿真与拐点判据的基本性质。

不依赖 GPU；需要 numpy、pandas、scikit-learn（与 demo 相同）。

    python tests/test_pipeline.py      # 没有 pytest 也行（内置 assert）
    python -m pytest tests/ -q         # 有 pytest 时
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from demo_synthetic import (  # noqa: E402
    FEATURES,
    add_features,
    evaluate,
    find_knee,
    make_synthetic_pv,
    simulate_storage,
)

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def test_synthetic_pv_is_reproducible_and_bounded():
    """合成出力：长度对、非负、归一化到 1 kWp 以内、同种子可复现。"""
    df = make_synthetic_pv(years=1, seed=0)
    assert len(df) == 24 * 365
    assert (df["power"] >= 0).all()
    assert df["power"].max() <= 1.0
    pd.testing.assert_frame_equal(df, make_synthetic_pv(years=1, seed=0))


def test_features_are_ex_ante_and_lag24_aligned():
    """特征只含事前可得量；lag24 必须严格等于昨日同时刻的实际出力。"""
    raw = make_synthetic_pv(years=1, seed=0)
    df = add_features(raw)
    assert set(FEATURES) <= set(df.columns)
    assert len(df) == len(raw) - 24, "lag24 应丢掉第一天"
    np.testing.assert_allclose(df["lag24"].to_numpy()[:100], raw["power"].to_numpy()[:100])


def test_evaluate_metrics_are_consistent():
    """时间顺序切分：训练+测试 = 全量；R² 落在 [0,1]；RMSE ≥ MAE。"""
    df = add_features(make_synthetic_pv(years=1, seed=0))
    m = evaluate(df, seed=0)
    assert m["n_train"] + m["n_test"] == len(df)
    assert 0.0 <= m["r2"] <= 1.0
    assert m["mae"] >= 0.0
    assert m["rmse"] >= m["mae"]


def test_zero_capacity_is_passthrough():
    """容量为 0 时储能既不能充也不能放：交付出力就是原始出力。"""
    rng = np.random.default_rng(0)
    pv = rng.uniform(0, 1, 500)
    target = pd.Series(pv).rolling(24, min_periods=1).mean().to_numpy()
    r0 = simulate_storage(pv, target, capacity=0.0)
    assert abs(r0["std"] - np.std(pv)) < 1e-12
    assert abs(r0["curtail_or_deficit"] - np.sum(np.abs(pv - target))) < 1e-9


def test_storage_dominance_grows_with_capacity():
    """容量越大，每一步都能把交付出力拉得更靠近目标：累计偏差单调不增，标准差不增。

    这条对贪心策略是可证的：大容量下的 SOC 始终 ≥ 小容量下的 SOC，
    于是每一步充电/放电都至少和小容量一样接近目标。
    """
    rng = np.random.default_rng(0)
    pv = rng.uniform(0, 1, 2000)
    target = pd.Series(pv).rolling(24, min_periods=1).mean().to_numpy()
    caps = (0.0, 0.25, 0.5, 1.0, 2.0)
    rows = [simulate_storage(pv, target, capacity=c) for c in caps]
    gaps = [r["curtail_or_deficit"] for r in rows]
    stds = [r["std"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(gaps, gaps[1:])), gaps
    assert all(b <= a + 1e-12 for a, b in zip(stds, stds[1:])), stds
    assert stds[-1] < stds[0], "足够大的容量应能明显平抑波动"


def test_knee_stops_when_marginal_gain_falls_below_threshold():
    """边际收益一旦低于阈值就停，取前一个容量。"""
    rows = [
        {"capacity_kwh_per_kwp": 0.0, "std": 1.0},
        {"capacity_kwh_per_kwp": 0.25, "std": 0.90},   # gain 0.100
        {"capacity_kwh_per_kwp": 0.50, "std": 0.85},   # gain 0.050
        {"capacity_kwh_per_kwp": 0.75, "std": 0.849},  # gain 0.001 < 0.005 → stop
        {"capacity_kwh_per_kwp": 1.00, "std": 0.50},   # 不应到达
    ]
    assert find_knee(rows, min_gain=0.005) == 0.50


def test_committed_demo_curve_matches_documented_knee():
    """仓库里归档的 demo 曲线应复现 README 写的拐点 2.50 kWh/kWp。"""
    path = os.path.join(RESULTS, "storage_curve.csv")
    if not os.path.exists(path):
        return  # 结果文件不在（例如只拿到源码包）就跳过
    rows = pd.read_csv(path).to_dict("records")
    knee = find_knee(rows)
    assert abs(knee - 2.50) < 1e-9, knee


if __name__ == "__main__":
    for fn in [test_synthetic_pv_is_reproducible_and_bounded,
               test_features_are_ex_ante_and_lag24_aligned,
               test_evaluate_metrics_are_consistent,
               test_zero_capacity_is_passthrough,
               test_storage_dominance_grows_with_capacity,
               test_knee_stops_when_marginal_gain_falls_below_threshold,
               test_committed_demo_curve_matches_documented_knee]:
        fn()
        print("PASS", fn.__name__)
    print("all pipeline self-checks passed")
