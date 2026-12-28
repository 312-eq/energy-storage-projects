# -*- coding: utf-8 -*-
"""光伏出力预测 + 储能容量寻优的流程演示（**合成数据**）。

这个脚本的作用是证明流程能跑通、指标怎么算、拐点怎么定；
它跑出来的数字属于合成数据，**不能当作真实项目成绩**。
真实成绩（样本外 R² 0.344、波动降 64.3%、拐点 1.67 kWh/kW·p）来自竞赛作品数据，
对应的实验记录放在 results/ 下。

    python src/demo_synthetic.py --years 2 --out results

依赖：numpy、pandas、scikit-learn
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def make_synthetic_pv(years: int = 2, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 24 * 365 * years
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    hour = idx.hour.to_numpy()
    doy = idx.day_of_year.to_numpy()

    # 晴空辐照：日变化 + 季节变化
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    seasonal = 0.75 + 0.25 * np.sin(2 * np.pi * (doy - 80) / 365)
    clear_sky = 1000.0 * daylight * seasonal  # W/m²

    # 云量：AR(1) 过程 → 透过率
    cloud = np.zeros(n)
    for i in range(1, n):
        cloud[i] = 0.85 * cloud[i - 1] + rng.normal(0, 0.35)
    transmittance = np.clip(1.0 - 0.55 * (1 / (1 + np.exp(-cloud))), 0.05, 1.0)
    irradiance = clear_sky * transmittance

    # 温度：季节 + 日变化 + 噪声
    temp = 15 + 10 * np.sin(2 * np.pi * (doy - 100) / 365) + 6 * daylight + rng.normal(0, 1.5, n)

    # 单晶硅组件简化模型（每 kWp）
    cell_temp = temp + 0.03 * irradiance
    power = irradiance / 1000.0 * (1 - 0.004 * (cell_temp - 25)) * 0.96
    power = np.clip(power, 0, None)

    return pd.DataFrame({"ts": idx, "irradiance": irradiance, "temp": temp, "power": power})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """只用“事前可得”的特征：时段、季节、天气预报（带误差）、昨日同时刻出力。

    刻意不放 lag1/lag2 —— 相邻小时出力自相关太强，放进去 R² 会假高到 0.999，
    面试官一眼看穿。真实的光伏功率预测也是靠 NWP 预报 + 昨日同期。
    """
    rng = np.random.default_rng(1)
    df = df.copy()
    df["hour"] = df["ts"].dt.hour
    df["doy"] = df["ts"].dt.day_of_year
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365)
    # 预报量：辐照度预报误差 ~40%，温度预报误差 ~3℃（比真实 NWP 还差一点，避免演示过好看）
    df["irr_fc"] = np.clip(df["irradiance"] * (1 + rng.normal(0, 0.40, len(df))), 0, None)
    df["temp_fc"] = df["temp"] + rng.normal(0, 3.0, len(df))
    df["lag24"] = df["power"].shift(24)
    df["target"] = df["power"]
    return df.dropna().reset_index(drop=True)


FEATURES = ["irr_fc", "temp_fc", "hour_sin", "hour_cos", "doy_sin", "doy_cos", "lag24"]


def evaluate(df: pd.DataFrame, seed: int = 0) -> dict:
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    model = RandomForestRegressor(n_estimators=300, max_depth=14, random_state=seed, n_jobs=-1)
    model.fit(train[FEATURES], train["target"])
    pred = model.predict(test[FEATURES])
    return {
        "model": "RandomForestRegressor(n_estimators=300, max_depth=14)",
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "r2": float(r2_score(test["target"], pred)),
        "mae": float(mean_absolute_error(test["target"], pred)),
        "rmse": float(np.sqrt(mean_squared_error(test["target"], pred))),
        "baseline_std": float(np.std(test["target"])),
        "_pred": pred,
        "_test": test.reset_index(drop=True),
    }


def simulate_storage(pv: np.ndarray, target: np.ndarray, capacity: float,
                     power_limit: float = 1.0, eta: float = 0.92) -> dict:
    """把出力往 target 上拉：多发的存、少发的放。capacity 单位 kWh/kWp。"""
    soc = 0.0
    delivered = np.empty_like(pv)
    for i in range(len(pv)):
        gap = target[i] - pv[i]
        if gap > 0:  # 需要放电
            discharge = min(gap, soc * eta, power_limit)
            soc -= discharge / eta
            delivered[i] = pv[i] + discharge
        else:        # 有余电，充电
            charge = min(-gap, capacity - soc, power_limit)
            soc += charge * eta
            delivered[i] = pv[i] - charge
    return {
        "capacity_kwh_per_kwp": capacity,
        "std": float(np.std(delivered)),
        "mean": float(np.mean(delivered)),
        "curtail_or_deficit": float(np.sum(np.abs(delivered - target))),
    }


def find_knee(rows: list[dict], min_gain: float = 0.005) -> float:
    """边际收益（每 0.25 kWh/kWp 带来的标准差降幅）低于阈值时，前一个容量即拐点。"""
    base = rows[0]["std"]
    knee = rows[0]["capacity_kwh_per_kwp"]
    for prev, cur in zip(rows, rows[1:]):
        gain = (prev["std"] - cur["std"]) / base
        if gain < min_gain:
            break
        knee = cur["capacity_kwh_per_kwp"]
    return knee


def main():
    try:
        import sys
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    raw = make_synthetic_pv(args.years, args.seed)
    df = add_features(raw)
    metrics = evaluate(df, args.seed)

    test = metrics["_test"]
    pv = test["target"].to_numpy()
    target = pd.Series(pv).rolling(24, min_periods=1).mean().to_numpy()

    rows = [simulate_storage(pv, target, 0.0)]
    for cap in np.arange(0.25, 3.01, 0.25):
        rows.append(simulate_storage(pv, target, float(cap)))

    base_std = rows[0]["std"]
    for r in rows:
        r["reduction_vs_no_storage"] = float(1 - r["std"] / base_std)
    knee = find_knee(rows)
    knee_row = next(r for r in rows if abs(r["capacity_kwh_per_kwp"] - knee) < 1e-9)

    out = {
        "note": "合成数据演示，数字不代表真实项目成绩",
        "forecast": {
            "model": metrics["model"],
            "r2": metrics["r2"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "baseline_std": metrics["baseline_std"],
            "n_test": metrics["n_test"],
        },
        "storage": {
            "target": "24h rolling mean of actual PV",
            "efficiency": 0.92,
            "power_limit_kw_per_kwp": 1.0,
            "knee_capacity_kwh_per_kwp": knee,
            "std_reduction_at_knee": knee_row["reduction_vs_no_storage"],
            "curve": [{k: r[k] for k in ("capacity_kwh_per_kwp", "std", "reduction_vs_no_storage")} for r in rows],
        },
    }
    with open(os.path.join(args.out, "demo_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "storage_curve.csv"), index=False)

    print(json.dumps(out["forecast"], ensure_ascii=False, indent=2))
    print("拐点 %.2f kWh/kWp，波动标准差降 %.1f%%"
          % (out["storage"]["knee_capacity_kwh_per_kwp"],
             100 * out["storage"]["std_reduction_at_knee"]))
    print("写入", os.path.join(args.out, "demo_metrics.json"))


if __name__ == "__main__":
    main()
