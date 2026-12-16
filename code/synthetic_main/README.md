# BBOT v20 第 4.2 节合成函数实验

包含 Ackley-20 和 Rastrigin-20，使用与 §4.3 相同的十种方法。BBOT 和 parallel MF-MES 各跑两种 LF 偏差。KB、CL-min、CL-max、LP、Vanilla BO、Random Search、SAASBO 和 TuRBO-TS 各跑一次，并在两种偏差的对比中复用结果。正式实验是每个种子 24 次、20 个种子，共 480 次完整优化运行。

| 设置 | 正式实验 |
|---|---|
| 批大小与单次优化的并行槽位 | 32 |
| 共享初始 HF 与每次 HF 上限 | 32、672 |
| LF 偏差 | 0.25、1 |
| 优化种子 | 2026112001 至 2026112020 |
| HF 和 LF 的计费成本 | 1、0.1 |
| MF-MES 总计费上限 | 739.2，包含初始化和已提交任务 |

## 安装

以下使用 Linux 的 Bash，建议 Python 3.10 或 3.11。解压后进入 `BBOT_v20_section4_2_server`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 核对计划与短测

```bash
python run_experiment.py --plan
python -u run_experiment.py --mode smoke --output results/smoke_v20 --workers 4 --mfmes-workers 1
```

`--plan` 显示正式运行数以及两档 LF 在每个函数上的 Pearson 和 Spearman 相关系数。每个函数的两档 LF 共用随机种子 2401 的 2,048 个扰动 Sobol 点。启动正式运行时会把这些系数和配对响应写入结果目录，便于检查保真度差异和响应分布。短测用单独的种子、每次最多 64 次 HF，覆盖 24 个组合。

## 启动正式实验

```bash
mkdir -p results
nohup .venv/bin/python -u run_experiment.py --output results/formal_v20 --workers 12 --mfmes-workers 2 >> results/formal_v20.log 2>&1 < /dev/null &
echo $! > results/formal_v20.pid
```

`--workers` 是可同时进行的完整优化运行数，`--mfmes-workers` 限制其中的 MF-MES 运行数。每个进程使用一个数值计算线程。单次优化内的 32 个槽位由论文协议固定，确定性的合成函数在批量完成时用向量化求值。MF-MES 使用虚拟时间的异步调度，HF 和 LF 的任务耗时设为 10 和 1 个时间单位。MF-MES 的联合模型内存占用较高，96 核、64 GB 服务器可从命令中的 12 个进程和 2 个 MF-MES 进程开始。

## 查看进度

在另一个 SSH 窗口进入解压目录后执行下面的命令。

```bash
.venv/bin/python watch_progress.py results/formal_v20
```

按 `Ctrl+C` 退出查看器，后台实验继续。当前运行列表约每 5 秒刷新一次，显示种子、函数、方法、偏差档、HF/LF 次数、批次或异步事件序号和当前最优 regret。输出目录中的 `progress.csv` 和 `progress.md` 覆盖全部运行。`summary.csv` 随各次运行完成而更新。每次运行的完整轨迹在 `runs/*/trace.csv`。

```bash
tail -f results/formal_v20.log
```

## 暂停与续跑

确认 PID 对应当前启动器后，可发送终止信号。

```bash
kill -TERM "$(cat results/formal_v20.pid)"
```

启动器会停止分派新运行。正在进行的运行在写完当前批次或 MF-MES 事件的检查点后暂停。看到暂停状态后，重新执行正式启动命令即可。续跑沿用原输出目录，从已有检查点接着计算，并跳过完整结果。可调整两个进程数。若服务器突然中断，当前尚未保存的批次或事件会重算。运行配置、随机种子、源码散列和依赖版本记在 `protocol.json`。

## 实现与记录

- BBOT 使用误差 GP 的完整后验协方差和增量 Cholesky 更新。参数采用 v20 附录 A。
- Random Search 在归一化搜索空间独立均匀取点。SAASBO 用 SAAS GP 和联合 qEI，沿用 BO4Mob 的 NUTS 设置（32 次预热、16 次采样、抽稀间隔 16，保留 1 个后验样本）。TuRBO-TS 在单个自适应信赖域内做联合后验 Thompson 采样，两个 20 维算例各用 4,000 个候选点。
- Vanilla BO 联合优化 qLogEI。parallel MF-MES 复用项目已有的缓存实现。联合 GP 在已完成观测数超过 2,560 后，超参数拟合使用全部 HF 和均匀抽取的 LF，使拟合子集为 1,024 个点。后验预测继续使用全部已完成数据。
- `lf_reference.json` 汇总两档 LF 的相关性。`lf_reference_pairs.csv` 保存各测试输入的 HF 和两个 LF 响应。这组诊断评价单独记录，优化过程使用各自的初始化和采样预算。
- `summary.csv` 每行对应一次完整运行。MF-MES 可先耗尽计费预算，因此该方法实际完成的 HF 数可能低于 672。比较轨迹时可分别对齐已完成 HF 次数和计费成本。
- 数值拟合终止警告会记录或计数。实际失败记录在 `failures.json` 和对应运行的 `failure.json`。退出码为 0 表示该组全部完成，130 表示暂停，1 表示有运行失败。
