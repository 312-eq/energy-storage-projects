# -*- coding: utf-8 -*-
"""只用 numpy 的物理自检：不装 ASE/MACE 也能跑。

    python -m pytest tests/ -q        # 有 pytest 时
    python tests/test_physics.py      # 没有 pytest 也行（内置 assert）
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from conductivity import ionic_conductivity, cell_volume_from_lattice  # noqa: E402
from msd import compute_msd, fit_diffusion, loglog_slope  # noqa: E402


def test_msd_of_linear_drift():
    """纯扩散的合成轨迹：每帧位移独立高斯，MSD 应线性增长（斜率 6D）。"""
    rng = np.random.default_rng(0)
    d_target = 1e-11          # m²/s
    dt = 1.0                  # ps
    n_frames, n_atoms = 400, 24
    # D[m²/s] → Å²/ps：乘以 1e8。三维随机行走 MSD(n) = 3 n σ²（每维方差 σ²），
    # 而 Einstein 关系是 MSD = 6 D t，故 σ² = 2 D Δt
    sigma = np.sqrt(2 * d_target * 1e8 * dt)  # Å，每维每步标准差
    steps = rng.normal(0, sigma, size=(n_frames, n_atoms, 3))
    positions = np.cumsum(steps, axis=0)

    lags, msd = compute_msd(positions)
    assert msd[0] > 0
    slope = loglog_slope(lags[1:], msd[1:])
    assert 0.8 < np.nanmedian(slope[5:]) < 1.2, "扩散段 log-log 斜率应在 1 附近"

    fit = fit_diffusion(lags, msd, t_start=20, t_end=150, dt_ps=dt)
    assert abs(fit["d_m2s"] - d_target) / d_target < 0.5, fit
    assert fit["r2"] > 0.95, fit


def test_conductivity_scales_with_z_squared():
    args = dict(d_m2s=1e-11, n_ions=96, volume_m3=1e-27, temperature_k=300.0)
    s1 = ionic_conductivity(z=1, **args)["sigma_s_per_m"]
    s2 = ionic_conductivity(z=2, **args)["sigma_s_per_m"]
    assert abs(s2 / s1 - 4.0) < 1e-9, "z² 必须使二价载流子的电导率为四倍"


def test_conductivity_hand_calculation():
    # n = 96 / 1e-27 = 9.6e28 m^-3；e²=2.567e-38；k_B*T=4.142e-21
    sigma = ionic_conductivity(d_m2s=1e-11, n_ions=96, volume_m3=1e-27)["sigma_s_per_m"]
    n = 96 / 1e-27
    expect = n * (1.602176634e-19 ** 2) * 1e-11 / (1.380649e-23 * 300.0)
    assert abs(sigma - expect) / expect < 1e-12


def test_cell_volume_cubic():
    v = cell_volume_from_lattice(10.0, 10.0, 10.0)
    assert abs(v - 1000e-30) < 1e-36


if __name__ == "__main__":
    for fn in [test_msd_of_linear_drift, test_conductivity_scales_with_z_squared,
               test_conductivity_hand_calculation, test_cell_volume_cubic]:
        fn()
        print("PASS", fn.__name__)
    print("all physics self-checks passed")
