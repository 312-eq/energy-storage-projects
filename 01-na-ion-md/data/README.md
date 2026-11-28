# data/ 目录

原始轨迹（`.traj`、`.npy`）与结构文件体积大（单条 256 原子 × 20 万步可达数 GB），**不进仓库**。

需要的文件：

| 文件 | 说明 | 是否入库 |
|---|---|---|
| `structure.cif` | 初始结构（含 Na 位点），来源与许可证写在这里 | 建议入库（小） |
| `*.traj` / `positions.npy` | MD 轨迹 | 不入库，用网盘/Release 附件 |
| `mace_medium.model` | MACE 权重 | 不入库，按官方说明下载 |

复现时把结构放进本目录，然后跑 `src/run_md.py`。
