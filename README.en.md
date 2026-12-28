English | [简体中文](README.md)

[![CI](https://github.com/312-eq/energy-storage-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/312-eq/energy-storage-projects/actions/workflows/ci.yml)

**Focus:** Modeling, simulation, and data analysis for energy storage and renewable energy systems.

Two runnable projects. All code in this repository is my own work. The `demo` scripts use synthetic data to demonstrate the workflow; real experimental data and results are documented in each project's `results/` folder.

| Project | What it does | Code status | Dependencies |
|---|---|---|---|
| [01 Machine-learning-potential MD of ion transport in sodium-ion solid electrolytes](01-na-ion-md/) | NVT Langevin dynamics with an ASE + MACE machine-learning potential; multi-origin MSD → Nernst–Einstein conversion to diffusion coefficient and ionic conductivity | Physics post-processing, plotting, and unit tests run; the main MD workflow needs ASE/MACE/GPU | ase, mace-torch, numpy, matplotlib |
| [02 PV output forecasting with co-optimization of storage capacity](02-pv-forecast/) | Random Forest forecasting of PV output, with residual-driven search for storage capacity and its knee point | Demo runs out of the box (synthetic data) | numpy, pandas, scikit-learn |

> Workflow validation for 01: a synthetic trajectory with a known D = 1e-11 m²/s recovers 1.15e-11 with R² 0.9999 (MSD slope drops from 1.94 to 1.07). This only shows that the code and acceptance criteria work — it is not a materials result. See the [01 README](01-na-ion-md/README.md).

## Quick start

```bash
# Physics post-processing for 01 (no GPU / MACE needed, numpy is enough)
cd 01-na-ion-md && python tests/test_physics.py

# Full workflow demo for 02 (synthetic data)
cd 02-pv-forecast && pip install -r requirements.txt && python src/demo_synthetic.py

# With make, two commands from the repo root
make test    # same as the 01 self-check above
make demo    # 02 pipeline self-check, then the demo above

# Windows without make: use the bundled script (same two things)
.\run.ps1 -Test
.\run.ps1 -Demo
```

## A note on the numbers (important)

- `demo_synthetic.py` in `02` runs on **synthetic data** to demonstrate the workflow and metric definitions; its metrics are optimistic.
- Results of the competition entry on **real data**: out-of-sample R² 0.344, output-fluctuation standard deviation reduced by 64.3% after adding storage, capacity knee point at 1.67 kWh/kW·p. Experiment notes are in `02-pv-forecast/results/real_results.md` (figures still to be added).
- The acceptance criteria for `01`: D on the order of 10⁻¹¹ m²/s, MSD transitioning from ballistic to linear, fit R² 0.95–0.995. The repository does **not** include the raw trajectories (tens of GB) or unpublished potential-comparison data.

## Layout

```
.
├── 01-na-ion-md/        Sodium-ion electrolyte MD: src/ (msd, conductivity, run_md, plot_msd), tests/, results/
├── 02-pv-forecast/      PV forecasting + storage sizing: src/, tests/, results/
├── Makefile             Linux/CI command entry (make test / test-02 / demo)
├── CITATION.cff         Citation metadata
└── run.ps1              Windows command entry (.\run.ps1 -Test / -Demo)
```

## Contact

Email: 3184603818@qq.com (for résumé applications; no public phone number)

> If this repository is useful to you, a star is appreciated. If you find a physics formula that is wrong, please open an issue — I'm still learning.
