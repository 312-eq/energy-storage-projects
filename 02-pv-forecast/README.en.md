English | [简体中文](README.md)

# PV Output Forecasting with Co-Optimization of Storage Capacity

First forecast PV output, then **use the forecast residuals to drive storage capacity sizing**, and finally report the knee: the capacity beyond which the marginal gain starts to flatten. Statistical modeling competition entry, first author.

## Idea

Many people forecast, but stop once the forecast is done. This project takes one more step: it treats **the forecast error itself** as an input to storage sizing — the larger the error, the more smoothing is needed and the more storage is required; as capacity keeps growing, the fluctuation reduction slows down, so a knee exists.

```
PV output → Random Forest forecast → residuals → storage sizing → output std vs capacity → knee
```

## Method

- **Model**: Random Forest regression on **ex-ante** features only (hour-of-day sine/cosine, seasonal sine/cosine, irradiance forecast, temperature forecast, same-hour-yesterday output). `lag1/lag2` are deliberately excluded: hour-to-hour autocorrelation is so strong that including them inflates R² to a spurious 0.999
- **Metrics**: out-of-sample R², MAE, RMSE (chronological split, no shuffling)
- **Storage simulation**: target is the 24 h rolling mean; surplus charges, deficit discharges, round-trip efficiency 0.92, power limit 1 kW/kWp; compare the standard deviation of "delivered output" across capacities
- **Knee criterion**: when an extra 0.25 kWh/kWp lowers the standard deviation by less than 0.5% of the baseline, the previous capacity is the knee

## Results

### Synthetic-data demo (`src/demo_synthetic.py`, runs out of the box)

| Metric | Value |
|---|---|
| Out-of-sample R² | 0.980 |
| MAE (per kWp) | 0.0126 |
| RMSE | 0.0249 |
| Output std (no storage) | 0.175 |
| Knee capacity | 2.50 kWh/kWp |
| Fluctuation reduction at knee | 74.4% |

![Storage sizing curve, synthetic demo](results/storage_curve_demo.png)

> **These numbers are optimistic**: the synthetic generating process is too clean, and Random Forest naturally regresses toward the conditional mean (smoothing out ramps), so the error looks small while the response to fast cloud cover is actually poor. Do not present them as results — they only show that the pipeline and metric definitions are right.

### Real data (competition entry)

| Metric | Value |
|---|---|
| Out-of-sample R² | **0.344** |
| Output-fluctuation std with storage | **down 64.3%** |
| Capacity knee | **1.67 kWh/kW·p** |

On real data R² is only 0.344 — which is what power forecasting actually looks like (cloud transitions, large irradiance-forecast error). The project's conclusion does not rest on R² but on the **residual-driven sizing** step: even when the forecast is imperfect, the statistical properties of the residuals still guide capacity selection.

## Layout

```
src/demo_synthetic.py           synthetic end-to-end: generate → features → RF → metrics → storage sizing → knee
src/plot_storage_curve.py       plot the capacity-vs-fluctuation curve and mark the knee
tests/test_pipeline.py          pipeline self-checks (data, ex-ante features, storage simulation, knee rule)
results/demo_metrics.json       metrics from the demo (reproducible)
results/storage_curve.csv       capacity-vs-fluctuation curve from the demo
results/storage_curve_demo.png  the curve above, as a figure
results/real_results.md         real competition results and figures (to be completed)
```

## Run

```bash
pip install -r requirements.txt
python tests/test_pipeline.py                       # pipeline self-check
python src/demo_synthetic.py --years 2 --out results
python src/plot_storage_curve.py                   # → results/storage_curve_demo.png (needs matplotlib)
```

The demo prints its metrics and writes `results/demo_metrics.json`. From the repo root, `make demo` / `.\run.ps1 -Demo` run the self-check first, then the demo.

## Limitations (the ones an interviewer will ask about)

- Only one model (RF); no comparison with XGBoost/LightGBM/persistence. A real project should include baselines
- The storage simulation is a first-order energy-level model: no power–energy coupling constraints, no degradation cost — not usable for engineering sizing as is
- Taking the 24 h rolling mean as the target curve is a simplification; real dispatch must consider tariffs, curtailment, and regulation signals
- The knee criterion depends on a threshold (0.5%); a different threshold moves the knee, so a sensitivity analysis is needed

## Next steps

1. Add baseline comparisons (persistence, XGBoost, LightGBM) with an MAE/RMSE table
2. Add power–energy coupling and cycling-cost to the storage model; a bi-objective "levelized cost vs fluctuation reduction"
3. Sensitivity analysis on the knee threshold (0.2%/0.5%/1%), plotting three curves
