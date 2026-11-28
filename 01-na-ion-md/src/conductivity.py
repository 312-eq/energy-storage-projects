# -*- coding: utf-8 -*-
"""Nernst–Einstein 关系：扩散系数 → 离子电导率。

σ = (N · z² · e² · D) / (V · k_B · T)

注意 z²：旧脚本漏了这一项，导致 Na⁺（z=1）看起来没问题、换成二价载流子就错 4 倍。
所有常数用 SI。
"""
from __future__ import annotations

E_CHARGE = 1.602176634e-19  # C
K_B = 1.380649e-23          # J/K


def ionic_conductivity(d_m2s: float, n_ions: int, volume_m3: float,
                       temperature_k: float = 300.0, z: int = 1) -> dict:
    """返回 S/m 与 S/cm。

    d_m2s: 扩散系数（m²/s）
    n_ions: 参与输运的载流子数（本项目为 96 个 Na⁺）
    volume_m3: 模拟盒体积（m³）
    """
    if volume_m3 <= 0:
        raise ValueError("volume_m3 必须为正")
    if temperature_k <= 0:
        raise ValueError("temperature_k 必须为正")

    n_density = n_ions / volume_m3               # 载流子数密度 m⁻³
    sigma_s_per_m = (n_density * (z ** 2) * (E_CHARGE ** 2) * d_m2s) / (K_B * temperature_k)
    return {
        "sigma_s_per_m": sigma_s_per_m,
        "sigma_s_per_cm": sigma_s_per_m / 100.0,   # 1 S/cm = 100 S/m
        "sigma_ms_per_cm": sigma_s_per_m / 100.0 * 1e3,
        "n_density_m3": n_density,
        "z": z,
        "temperature_k": temperature_k,
    }


def cell_volume_from_lattice(a_ang: float, b_ang: float, c_ang: float,
                             alpha: float = 90.0, beta: float = 90.0, gamma: float = 90.0) -> float:
    """晶胞体积（Å³ → m³）。默认正交；三方/单斜请传角度。"""
    import math
    ca, cb, cg = (math.cos(math.radians(x)) for x in (alpha, beta, gamma))
    v_ang3 = a_ang * b_ang * c_ang * math.sqrt(max(0.0, 1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg))
    return v_ang3 * 1e-30  # 1 Å³ = 1e-30 m³
