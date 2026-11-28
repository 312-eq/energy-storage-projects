# 结果（真实数据，待补全）

> 这个目录放**真实实验**的结果，不是合成数据的 demo。合成数据的演示结果在 `../../02-pv-forecast/results/demo_metrics.json`，本项目的流程验证写在 `../README.md` 的表格里。

## 已完成

- 300 K 单点：D ≈ 10⁻¹¹ m²/s 量级，MSD 先弹道后线性，扩散段拟合 R² 0.95–0.995，逐项验收通过
- 拟合窗口、log-log 斜率、电导率换算明细见 `result_300K.json`（从 `runs/300K/result.json` 拷过来）
- `result_example.json`：`run_md.py` 的输出格式示例（数值来自合成轨迹，只说明字段含义）

## 待补

| 内容 | 状态 |
|---|---|
| MSD 曲线图（真实数据，log-log + 线性拟合段标注） | 待画（可用 `src/plot_msd.py`） |
| 多温度点（400/500/600 K）的 D | 待跑 |
| Arrhenius 拟合（ln D vs 1/T）与活化能 Ea | 待跑 |
| 有限尺寸外推（128/256/512 原子） | 待跑 |
| 与文献电导率对标表 | 待整理 |

## 怎么补

```bash
python src/run_md.py --structure data/structure.cif --temperature 400 --out runs/400K
python src/run_md.py --structure data/structure.cif --temperature 500 --out runs/500K
python src/run_md.py --structure data/structure.cif --temperature 600 --out runs/600K
# 然后把四个 result.json 里的 d_m2s 拿去做 Arrhenius 拟合
```

图用 matplotlib 画，风格建议：白底、无网格、误差棒写清来源，图注里注明“合成/真实”。
