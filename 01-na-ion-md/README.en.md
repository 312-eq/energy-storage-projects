English | [简体中文](README.md)

# Machine-Learning-Potential Simulation of Ion Transport in Sodium-Ion Solid Electrolytes

Replace first-principles calculations with a machine-learning potential (MACE), run NVT molecular dynamics of a sodium-ion solid electrolyte, and back out the diffusion coefficient and ionic conductivity from the mean-square displacement (MSD). Independent research project, ongoing since September 2026.

[Why](#why-this-project) · [Method](#method) · [Fixed defects](#three-classes-of-fixed-script-defects) · [Workflow validation](#workflow-validation-synthetic-trajectory-not-measured-data) · [Install & run](#install-and-run) · [Limitations](#limitations-stated-plainly) · [Next steps](#next-steps)

## Why this project

The bottleneck of solid electrolytes is ionic conductivity. DFT is accurate but cannot handle large systems or long times; classical potentials are fast but inaccurate. Machine-learning potentials sit in between: near-DFT accuracy at near-classical speed. What this project is after is **an acceptance-checked workflow**, not a single number from a single run.

## Method

1. **System**: 256-atom supercell (fixed project convention), tracking the displacement of the **96 Na⁺** ions
2. **Potential**: the MACE machine-learning potential from Materials Project, accessed through ASE's calculator interface
3. **Dynamics**: NVT Langevin thermostat, 1 fs time step
4. **Post-processing**:
   - MSD averaged over multiple time origins (all origins expanded, not just the first frame)
   - log-log slope to separate the ballistic regime (≈2) from the diffusive regime (≈1)
   - linear fit `MSD = 6 D t + b` on the diffusive regime, with R²
   - Nernst–Einstein: `σ = N z² e² D / (V k_B T)` — **z² must be explicit**
5. **Acceptance criteria** (hard-coded in `src/msd.py: acceptance_check`):
   - D on the order of 10⁻¹¹ m²/s
   - MSD ballistic first, then linear
   - Diffusive-regime fit R² between 0.95 and 0.995

## Three classes of fixed script defects

| Defect | Symptom | How it is handled now |
|---|---|---|
| MSD not origin-expanded | Displacement computed only from the first frame: noisy statistics, D biased low | `compute_msd` averages over all time origins |
| Hard-coded fit window | Breaks when temperature or system changes; R² jumps around | Window passed as a parameter; `auto_pick_diffusion_window` picks the regime from the log-log slope |
| z² missing in conductivity | Invisible for Na⁺ (z=1); wrong by 4× for divalent carriers | `conductivity.ionic_conductivity` takes z explicitly, with a unit test |

## Layout

```
src/
  msd.py            multi-origin MSD, log-log regime detection, diffusion fit, acceptance check
  conductivity.py   Nernst–Einstein conversion (with z²), cell volume
  run_md.py         CLI entry: build supercell → attach MACE → run NVT → write result.json
  plot_msd.py       plot the MSD curve and diffusive fit (for papers / README)
tests/
  test_physics.py   numpy-only physics self-check (fit recovers a known D; z² fourfold relation)
results/
  README.md         results table and figures (real data)
data/
  README.md         trajectories and structure files are not committed
```

## Workflow validation (synthetic trajectory, not measured data)

Feed a Langevin trajectory with a **known** D = 1e-11 m²/s (60 ps, 48 ions) through the pipeline and see whether it is recovered:

| t (ps) | MSD (Å²) | local log-log slope |
|---|---|---|
| 0.10 | 5.7e-05 | 1.94 |
| 0.50 | 1.13e-03 | 1.73 |
| 1.00 | 3.53e-03 | 1.55 |
| 2.00 | 9.59e-03 | 1.33 |
| 4.00 | 2.29e-02 | 1.20 |
| 8.00 | 4.99e-02 | 1.07 |
| 15.0 | 9.88e-02 | 1.07 |

The slope drops from ≈2 (ballistic) to ≈1 (diffusive); with a fit window of frames 301–1500 the pipeline recovers **D = 1.15e-11 m²/s, R² 0.9999**.

This only shows that the code and acceptance criteria work — **it is not a result for any real material**. For tables and figures on real data, see `results/README.md`.

Plotting script (run locally, needs matplotlib):

```bash
python src/plot_msd.py --positions runs/300K/positions.npy --result runs/300K/result.json \
    --dt-ps 0.01 --out results/msd_300K.svg --subsample 20
```

## Install and run

```bash
pip install -r requirements.txt

# Physics post-processing self-check (no GPU / MACE needed)
python tests/test_physics.py

# Full MD (needs a GPU and the MACE weights; the model is downloaded automatically on first run)
python src/run_md.py --structure data/structure.cif --temperature 300 \
    --steps 200000 --dt-fs 1.0 --supercell 4 --elements Na --out runs/300K
```

Writes `runs/300K/result.json` with the fit window, D, R², log-log slope, conductivity, and the itemized acceptance results.

## Limitations (stated plainly)

- The accuracy ceiling is set by the potential: configurations outside the MACE training set (e.g. highly doped interfaces) are not reliable
- Finite-size effects: 256 atoms bias the diffusion coefficient systematically; 2–4 sizes are usually needed for extrapolation
- A single temperature point means little: the next step is 400/500/600 K for an Arrhenius fit and the activation energy Ea
- Whether low-frequency diffusion has truly entered the linear regime depends on sampling length; currently judged from the MSD slope, still needs longer trajectories

## Next steps

1. Real structure + multiple temperatures → Arrhenius fit → Ea
2. Finite-size extrapolation (128/256/512 atoms)
3. Benchmark against literature conductivities, write up in results/README.md
