# -*- coding: utf-8 -*-
"""NVT 朗之万分子动力学 + MSD/电导率后处理（命令行入口）。

依赖：ase、mace-torch（GPU 可选）。没有装 MACE 时脚本会直接报错退出，不会静默降级。

示例：
    python src/run_md.py --structure structure.cif --temperature 300 \
        --steps 200000 --dt-fs 1.0 --supercell 4 --elements Na --out runs/300K
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conductivity import cell_volume_from_lattice, ionic_conductivity  # noqa: E402
from msd import acceptance_check, auto_pick_diffusion_window, compute_msd, fit_diffusion, loglog_slope  # noqa: E402

TARGET_ATOMS = 256  # 项目固定口径：256 原子超胞
TARGET_MOBILE = 96   # 追踪 96 个 Na⁺


def build_system(structure_path: str, supercell: int, mobile_element: str):
    try:
        from ase.io import read
    except ImportError:
        raise SystemExit("需要 ase：pip install ase")

    atoms = read(structure_path)
    atoms = atoms * (supercell, supercell, supercell)
    if len(atoms) != TARGET_ATOMS:
        print("[warn] 超胞后原子数 %d，与项目口径 %d 不一致；检查 supercell" % (len(atoms), TARGET_ATOMS))

    indices = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == mobile_element]
    if not indices:
        raise SystemExit("结构里没有元素 %s" % mobile_element)
    if len(indices) != TARGET_MOBILE:
        print("[warn] 迁移离子数 %d，与项目口径 %d 不一致" % (len(indices), TARGET_MOBILE))
    return atoms, indices


def attach_mace(atoms, model_path: str | None):
    try:
        from mace.calculators import mace_mp
    except ImportError:
        raise SystemExit("需要 mace-torch：pip install mace-torch（或按 README 的离线安装说明）")
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device="cuda")
    atoms.calc = calc
    return atoms


def run_nvt(atoms, temperature: float, steps: int, dt_fs: float, friction: float):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature)
    dyn = Langevin(atoms, dt_fs * units.fs, temperature_K=temperature, friction=friction / units.fs)
    traj = []

    def record():
        traj.append(atoms.get_positions())

    dyn.attach(record, interval=10)  # 每 10 步存一帧
    dyn.run(steps)
    return np.asarray(traj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--structure", required=True)
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--dt-fs", type=float, default=1.0)
    ap.add_argument("--supercell", type=int, default=4)
    ap.add_argument("--elements", default="Na")
    ap.add_argument("--friction", type=float, default=0.01, help="Langevin 摩擦系数 1/fs")
    ap.add_argument("--fit-start", type=int, default=None, help="MSD 拟合窗口起点（帧），默认自动判别")
    ap.add_argument("--fit-end", type=int, default=None)
    ap.add_argument("--out", default="runs/300K")
    args = ap.parse_args()

    atoms, indices = build_system(args.structure, args.supercell, args.elements)
    attach_mace(atoms, None)
    positions = run_nvt(atoms, args.temperature, args.steps, args.dt_fs, args.friction)

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "positions.npy"), positions)

    frame_dt_ps = args.dt_fs * 1e-3 * 10  # 每 10 步一帧
    lags, msd = compute_msd(positions, atom_indices=indices)

    if args.fit_start is None or args.fit_end is None:
        t0, t1 = auto_pick_diffusion_window(lags, msd)
    else:
        t0, t1 = args.fit_start, args.fit_end

    fit = fit_diffusion(lags, msd, t0, t1, frame_dt_ps)
    slope = loglog_slope(lags, msd)
    ballistic = float(np.nanmedian(slope[2:10]))
    diffusive = float(np.nanmedian(slope[-(t1 - t0) :] if t1 > t0 else slope[-10:]))

    cell = atoms.get_cell()
    a, b, c = (np.linalg.norm(v) for v in cell)
    volume = cell_volume_from_lattice(a, b, c)
    cond = ionic_conductivity(fit["d_m2s"], len(indices), volume, args.temperature)

    ok, items = acceptance_check(fit["d_m2s"], fit["r2"], ballistic, diffusive)
    result = {
        "temperature_k": args.temperature,
        "n_atoms": int(len(atoms)),
        "n_mobile": int(len(indices)),
        "frame_dt_ps": frame_dt_ps,
        "fit_window_frames": [t0, t1],
        "msd_fit": fit,
        "loglog_slope": {"ballistic": ballistic, "diffusive": diffusive},
        "conductivity": cond,
        "acceptance": {"passed": ok, "items": [{"criterion": n, "passed": p, "value": v} for n, p, v in items]},
    }
    with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result["acceptance"], ensure_ascii=False, indent=2))
    print("D = %.3e m²/s, R² = %.4f, σ = %.3f mS/cm"
          % (fit["d_m2s"], fit["r2"], cond["sigma_ms_per_cm"]))
    print("结果写入", os.path.join(args.out, "result.json"))


if __name__ == "__main__":
    main()
