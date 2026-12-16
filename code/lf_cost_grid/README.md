# BBOT 论文 4.2.2 · LF 信息量与成本比

## 服务器运行

在服务器解压并进入 `BBOT_section4_2_2_LF_grid`。使用原实验环境，或用 Python 3.10/3.11 安装 `requirements.txt`。本包只需要 NumPy 和 SciPy。

```bash
python -m pip install -r requirements.txt
python run_experiment.py --plan
python -u run_experiment.py --mode smoke --workers 2 --output results/smoke
nohup python -u run_experiment.py --workers 16 --output results/formal > formal.log 2>&1 &
echo $! > formal.pid
```

`--workers` 是同时执行的独立运行数。每个工作进程使用一个 BLAS 线程。正式实验的算法批大小固定为 32。短测用一个专用种子，跑两个函数各自的最低、最高信息量和无 LF 对照，用来检查安装与输出。

进度见 `results/formal/progress.md`、`results/formal/progress.csv` 和 `formal.log`。`runs/` 下每个任务的 `trace.csv` 保存已完成批次的 HF/LF 次数、当前最好值与耗时。`progress.md` 会列出两种算法及历史对照来源。

```bash
head -n 6 results/formal/progress.md
tail -f formal.log
```

前台运行可用 Ctrl+C 暂停。后台运行可使用 `kill -TERM "$(cat formal.pid)"`，让当前批次完成并写入检查点后退出。重新执行正式启动命令，从已保存的批次继续。已完成任务自动跳过。单个任务失败时细节写入 `runs/.../failure.json`。使用同一输出目录时只启动一个主进程。

要用相同环境重新跑无 LF 对照，可在正式运行命令中加 `--rerun-control` 并另设输出目录。默认复用的对照来自 `BBOT_v46_synthetic_stress_results_20261128.zip`，含 40 条配对轨迹。归档中记录了源文件及核心算法文件的校验值。程序启动时核对算法文件、32 个初始点及初始 HF 值。

## 实验设计

| 参数 | 设置 |
|---|---|
| HF 函数 | Ackley-20、Rastrigin-20 |
| 方法 | BBOT、BBOT-HF-penalty |
| 种子 | `2026112001`–`2026112020` |
| 初始化与批大小 | 初始化 32 个 Sobol HF 点，正式批大小 32 |
| 单次运行上限 | 两组均为 672 HF，含初始化。BBOT 同点评价 672 LF，对照为 0 LF |
| LF 信息量 | 目标 R² 取 0.15、0.25、0.40、0.50、0.61、0.70、0.80、0.85、0.90、0.96 |
| LF/HF 成本比 | 0.025、0.05、0.075、0.10、0.125、0.167、0.20、0.25、0.33、0.50 |
| 成本检查点 | 320 和 672 个 HF 等效成本单位 |

两种算法共享主 GP、信赖域规则和带位置惩罚的 EI。BBOT 用误差 GP 均值修正 LF 伪观测。BBOT-HF-penalty 使用临时主 GP 均值作为伪观测。LF 保留平滑偏差形式。每个函数用 2,048 个 Sobol 点（种子 2401）校准偏差强度，用另外 2,048 个 Sobol 点（种子 2407）计算实际 R²（Pearson 平方）和 Spearman 系数。这些点用于定义实验场景。

默认新增 400 次 BBOT 运行。每条轨迹按 `HF + rho × LF` 折算 10 档累计成本。统计取给定预算内最后一个已完成检查点的最佳 HF 结果，包含初始化和重启设计的成本。`trace.csv` 的 `charged_cost` 沿用原代码中的 0.10 成本参考列。汇总使用 HF/LF 实际次数重新核算各档成本比。

## 汇总输出

- `lf_validation.csv` 记录每个函数各档的偏差幅度、目标和实测 R²。
- `heatmap_data.csv` 在正式模式下有 400 个格子，覆盖两个函数、两个预算、10 档信息量和 10 档成本。`pairs` 为当前完成的配对数。完整实验每个格子有 20 对。
- `paired_summary.csv` 还包含固定 672 次 HF 的比较。`mean_delta` 为 BBOT 减 BBOT-HF-penalty，负值有利于 BBOT。完整格子给出按种子重抽样的点态 95% bootstrap 区间。
- `paired_by_seed.csv` 记录每对运行的结果以及截点使用的 HF/LF 次数与成本。

程序在正常结束或暂停后生成汇总。进程停止时也可单独重新汇总，运行选项应与原任务一致。

```bash
python run_experiment.py --summarize-only --output results/formal
```
