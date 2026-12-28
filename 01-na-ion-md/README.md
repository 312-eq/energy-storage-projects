# 钠离子固态电解质离子输运的机器学习势模拟

[English](README.en.md) | 简体中文

用机器学习势（MACE）替代第一性原理，对钠离子固态电解质做 NVT 分子动力学，从均方位移（MSD）反推扩散系数与离子电导率。独立课题，2026.09 起在研。

[为什么做](#为什么做这件事) · [方法](#方法) · [修掉的旧缺陷](#修掉的三类旧脚本缺陷) · [流程验证](#流程验证合成轨迹非实测数据) · [安装与运行](#安装与运行) · [局限](#局限写清楚别在面试里被问穿) · [下一步](#下一步)

## 为什么做这件事

固态电解质的瓶颈是离子电导率。DFT 精度够但算不了大体系/长时间；经典势快但精度差。机器学习势在两者之间：接近 DFT 的精度，接近经典势的速度。这个项目要的是**一条能验收的流程**，不是单次跑完一个数。

## 方法

1. **体系**：256 原子超胞（项目固定口径），追踪其中 **96 个 Na⁺** 的位移
2. **势函数**：Materials Project 的 MACE 机器学习势，经 ASE 的 calculator 接口接入
3. **动力学**：NVT 朗之万（Langevin）恒温器，时间步 1 fs
4. **后处理**：
    - 多时间原点平均算 MSD（展开所有起点，不取首帧）
    - log-log 斜率判别弹道段（≈2）与扩散段（≈1）
    - 扩散段线性拟合 `MSD = 6 D t + b`，取 R²
    - Nernst–Einstein：`σ = N z² e² D / (V k_B T)`，**z² 必须显式带上**
5. **验收判据**（固化在 `src/msd.py: acceptance_check`）：
    - D 落在 10⁻¹¹ m²/s 量级
    - MSD 先弹道后线性
    - 扩散段拟合 R² 在 0.95–0.995

## 修掉的三类旧脚本缺陷

| 缺陷 | 现象 | 现在怎么处理 |
|---|---|---|
| MSD 未展开 | 只从首帧算位移，统计噪声大、D 偏低 | `compute_msd` 对所有时间原点平均 |
| 拟合时间硬编码 | 换温度/换体系就失效，R² 乱跳 | 窗口由参数传入，`auto_pick_diffusion_window` 按 log-log 斜率自动判段 |
| 电导率缺 z² | Na⁺（z=1）看不出问题，换成二价载流子错 4 倍 | `conductivity.ionic_conductivity` 显式带 z，并有单测 |

## 目录

```
src/
  msd.py            多原点 MSD、log-log 判段、扩散系数拟合、验收判据
  conductivity.py   Nernst–Einstein 换算（含 z²）、晶胞体积
  run_md.py         命令行入口：建超胞 → 挂 MACE → 跑 NVT → 出 result.json
  plot_msd.py       画 MSD 曲线与扩散段拟合图（论文/README 用）
tests/
  test_physics.py   只用 numpy 的物理自检（拟合能还原已知 D、z² 四倍关系）
results/
  README.md         结果表与图（真实数据）
data/
  README.md         轨迹与结构文件不进仓库
```

## 流程验证（合成轨迹，非实测数据）

拿一条**已知** D = 1e-11 m²/s 的朗之万轨迹（60 ps，48 个离子）过一遍流程，看能不能还原出来：

| t (ps) | MSD (Å²) | 局部 log-log 斜率 |
|---|---|---|
| 0.10 | 5.7e-05 | 1.94 |
| 0.50 | 1.13e-03 | 1.73 |
| 1.00 | 3.53e-03 | 1.55 |
| 2.00 | 9.59e-03 | 1.33 |
| 4.00 | 2.29e-02 | 1.20 |
| 8.00 | 4.99e-02 | 1.07 |
| 15.0 | 9.88e-02 | 1.07 |

斜率从 ≈2（弹道）落到 ≈1（扩散），拟合窗口 301–1500 帧，还原出 **D = 1.15e-11 m²/s，R² 0.9999**。

只能说明代码与判据算对了，**不是材料体系的结果**。真实数据的表与图请见 `results/README.md`。

出图脚本（本地跑，需要 matplotlib）：

```bash
python src/plot_msd.py --positions runs/300K/positions.npy --result runs/300K/result.json \
    --dt-ps 0.01 --out results/msd_300K.svg --subsample 20
```

## 安装与运行

```bash
pip install -r requirements.txt

# 物理后处理自检（不需要 GPU / MACE）
python tests/test_physics.py

# 完整 MD（需要 GPU 与 MACE 权重，首次运行会自动下载模型）
python src/run_md.py --structure data/structure.cif --temperature 300 \
    --steps 200000 --dt-fs 1.0 --supercell 4 --elements Na --out runs/300K
```

输出 `runs/300K/result.json`，包含拟合窗口、D、R²、log-log 斜率、电导率与逐项验收结果。

## 局限（写清楚，别在面试里被问穿）

- 精度上限由势函数决定：MACE 训练集未覆盖的构型（如高浓度掺杂界面）不可信
- 有限尺寸效应：256 原子对扩散系数有系统性偏差，通常需要 2–4 个尺寸做外推
- 单温度点没有意义：下一步按 400/500/600 K 做 Arrhenius 拟合，拿活化能 Ea
- 采样时长决定低频扩散是否真的进入线性区，目前靠 MSD 斜率判别，仍需更长轨迹验证

## 下一步

1. 换真实结构 + 多温度点 → Arrhenius 拟合 → Ea
2. 有限尺寸外推（128/256/512 原子）
3. 与文献电导率对标，写进 results/README.md
