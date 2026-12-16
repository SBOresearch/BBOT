# 第 4.2 节 Parallel MF-MES 等量实验

程序运行 §4.2 的 parallel MF-MES。Ackley-20、Rastrigin-20 各用两档 LF 偏差和与 BBOT 相同的 20 个种子，共 80 次运行。同一函数和种子的初始 HF–LF 配对点沿用现有实验设计。

| 设置 | 正式实验 |
|---|---|
| 批大小与单次优化的并行槽位 | 32 |
| 初始 HF 和 LF | 各 32 次 |
| 完成时的 HF 和 LF | 各 672 次，均含初始化 |
| LF 偏差 | 0.25、1 |
| 优化种子 | 2026112001 至 2026112020 |
| HF 和 LF 的计费成本 | 1、0.1 |
| 完成时的总计费成本 | 739.2 |

## 安装

以下使用 Linux 的 Bash，建议 Python 3.10 或 3.11。解压后进入 `BBOT_section4_2_MFMES_matched_counts`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 核对计划与短测

```bash
python run_experiment.py --plan
python -u run_experiment.py --mode smoke --output results/mfmes_smoke --workers 2
```

`--plan` 显示正式运行数以及两档 LF 在每个函数上的 Pearson 和 Spearman 相关系数。每个函数的两档 LF 共用随机种子 2401 的 2,048 个扰动 Sobol 点。启动时把相关系数和配对响应写入结果目录。短测用单独的种子，覆盖两个函数和两档 LF 偏差，每次完成 64 次 HF 和 64 次 LF。

## 启动正式实验

```bash
mkdir -p results
nohup .venv/bin/python -u run_experiment.py --output results/mfmes_matched --workers 8 >> results/mfmes_matched.log 2>&1 < /dev/null &
echo $! > results/mfmes_matched.pid
```

`--workers` 控制同时运行的独立 MF-MES 任务数，默认 8。每个进程使用一个数值计算线程。单次优化内有 32 个异步评价槽位，HF 和 LF 分别耗费 10 和 1 个虚拟时间单位。程序按已完成和在途评价扣减各自名额。任一保真度名额用完后，继续安排另一种评价，直到两边各完成 672 次。最终性能按已完成 HF 的最优目标值报告。

使用这里的新输出目录保存等量实验。其他算法的既有结果留在原目录。

## 查看进度

在另一个 SSH 窗口进入解压目录后执行下面的命令。

```bash
.venv/bin/python watch_progress.py results/mfmes_matched
```

按 `Ctrl+C` 退出查看器，后台实验继续。当前运行列表约每 5 秒刷新一次，显示种子、函数、方法、偏差档、HF/LF 次数、批次或异步事件序号和当前最优 regret。输出目录中的 `progress.csv` 和 `progress.md` 覆盖全部运行。`summary.csv` 随各次运行完成而更新。每次运行的完整轨迹在 `runs/*/trace.csv`。

```bash
tail -f results/mfmes_matched.log
```

## 暂停与续跑

确认 PID 对应当前启动器后，可发送终止信号。

```bash
kill -TERM "$(cat results/mfmes_matched.pid)"
```

启动器会停止分派新运行。在跑的任务写完当前事件的检查点后暂停。重新执行正式启动命令即可从同一个目录续跑。可调整 `--workers`。若服务器突然中断，当前尚未保存的事件会重算。运行配置、随机种子、源码散列和依赖版本记在 `protocol.json`。

## 实现与记录

- 采用现有的 MF-MES 联合 GP 和单位成本信息增益计算。正式实验最多使用 1,344 条观测，后验预测使用全部已完成数据。
- `lf_reference.json` 汇总两档 LF 的相关性。`lf_reference_pairs.csv` 保存各测试输入的 HF 和两个 LF 响应。这组诊断评价单独记录，优化过程使用各自的初始化和采样预算。
- `summary.csv` 每行对应一次完整运行。比较轨迹时可分别对齐已完成 HF 次数和计费成本。
- 数值拟合终止警告会记录或计数。实际失败记录在 `failures.json` 和对应运行的 `failure.json`。退出码为 0 表示该组全部完成，130 表示暂停，1 表示有运行失败。
