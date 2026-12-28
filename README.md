[English](README.en.md) | 简体中文

[![CI](https://github.com/312-eq/energy-storage-projects/actions/workflows/ci.yml/badge.svg)](https://github.com/312-eq/energy-storage-projects/actions/workflows/ci.yml)

　方向：储能与新能源系统的建模、仿真与数据分析

两个可以跑起来的项目。仓库里的代码是我自己写的；`demo` 脚本用合成数据演示流程，真实实验数据与结果在各自的 `results/` 里说明。

| 项目 | 做什么 | 代码状态 | 依赖 |
|---|---|---|---|
| [01 钠离子固态电解质离子输运的机器学习势模拟](01-na-ion-md/) | ASE + MACE 机器学习势跑 NVT 朗之万动力学，多时间原点 MSD → Nernst–Einstein 换算扩散系数与离子电导率 | 物理后处理、出图与单测可跑；MD 主流程需 ASE/MACE/GPU | ase、mace-torch、numpy、matplotlib |
| [02 光伏出力预测与储能容量协同优化](02-pv-forecast/) | 随机森林预测光伏出力，以残差驱动储能容量寻优，定容量拐点 | demo 可直接跑（合成数据） | numpy、pandas、scikit-learn |

> 01 的流程验证：拿已知 D=1e-11 m²/s 的合成轨迹跑一遍，还原出 1.15e-11、R² 0.9999（MSD 斜率从 1.94 落到 1.07），只证明代码与判据算对了，不是材料结果。详见 [01 的 README](01-na-ion-md/README.md)。

## 快速开始

```bash
# 01 的物理后处理（不需要 GPU / MACE，numpy 就够）
cd 01-na-ion-md && python tests/test_physics.py

# 02 的完整流程演示（合成数据）
cd 02-pv-forecast && pip install -r requirements.txt && python src/demo_synthetic.py

# 装了 make 的话，仓库根目录两条命令搞定
make test    # = 上一条 01 的自检
make demo    # = 02 的流程自检 + 上一条演示

# Windows 没装 make：用仓库自带脚本（同样是这两件事）
.\run.ps1 -Test
.\run.ps1 -Demo
```

## 关于数字的说明（重要）

- `02` 的 `demo_synthetic.py` 跑的是**合成数据**，目的是证明流程与指标定义，指标会偏乐观；
- 竞赛作品在**真实数据**上的结果是：样本外 R² 0.344、配置储能后出力波动标准差下降 64.3%、容量拐点 1.67 kWh/kW·p，实验记录整理在 `02-pv-forecast/results/real_results.md`（待补全图表）；
- `01` 的验收判据是 D 落在 10⁻¹¹ m²/s 量级、MSD 先弹道后线性、拟合 R² 0.95–0.995；仓库里**不含**原始轨迹（几十 GB）与未发表的势函数对比数据。

## 目录

```
.
├── 01-na-ion-md/        钠离子电解质 MD：src/（msd、conductivity、run_md、plot_msd）、tests/、results/
├── 02-pv-forecast/      光伏预测 + 储能寻优：src/、tests/、results/
├── Makefile             Linux/CI 命令入口（make test / test-02 / demo）
├── CITATION.cff         引用元数据
└── run.ps1              Windows 命令入口（.\run.ps1 -Test / -Demo）
```

## 联系

邮箱：3184603818@qq.com　｜　（简历投递用，非公开手机号）

> 如果这个仓库对你有用，点个 star；如果发现物理公式写错了，欢迎开 issue —— 我还在学。
