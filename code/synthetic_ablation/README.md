# BBOT 五版本合成函数对照实验

本包沿用论文第 4.2 节的四个设置。

| 函数 | LF 偏差 |
|---|---|
| Ackley-20 | 0.25、1.0 |
| Rastrigin-20 | 0.25、1.0 |

| 版本 | 批内伪评估 | 误差协方差 | 选点评分 |
|---|---|---|---|
| BBOT-HF | 临时主 GP 预测均值 | — | EI |
| BBOT-mean | 误差 GP 均值修正的 LF | — | 更新后的 EI |
| BBOT | 误差 GP 均值修正的 LF | 完整协方差 | 更新后的 EI |
| BBOT-mean-PEI | 误差 GP 均值修正的 LF | — | 更新后的 EI 乘位置惩罚 |
| BBOT-PEI | 误差 GP 均值修正的 LF | 完整协方差 | 更新后的 EI 乘位置惩罚 |

PEI 位置因子沿用高斯形式。对每个批内已选点，因子为 1 减去该点与候选点的高斯相似度。
距离按批首主 GP 的各维拟合长度尺度计算，批内冻结。统一用 LogEI 求解，PEI 的对数
惩罚同时用于筛选候选点和 L-BFGS-B 求解。每批首点的惩罚因子为 1。补充惩罚的两个版本
均按原流程用 LF 更新临时 GP。BBOT-mean 和 BBOT-mean-PEI 保留主 GP 的对角噪声模型，
误差 GP 只提供均值修正。

所有方法使用相同的原版信赖域规则、512 个 Sobol 候选点、10 个 L-BFGS-B 启动点和
同种子初始 HF 设计。正式实验使用 (q=32)、32 个初始 HF 点、672 次 HF 总预算和
种子 2026112001 至 2026112020。使用 LF 的版本各有 672 次 LF 预算，包含初始化及重启，
每次 HF 配对一次 LF。BBOT-HF 每个函数和种子仅运行一次，该结果可用于两档 LF 偏差对照。
共 360 次优化运行。2,048 点 LF 参考设计也沿用原 4.2。

## Linux 服务器启动

建议 Python 3.10–3.12。解压后进入 BBOT_section4_2_PEI_ablation 目录。依赖为 NumPy 和 SciPy。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_experiment.py --plan
```

先跑前 5 个种子的 90 次配对运行：

```bash
python -u run_experiment.py --output results/formal --seed-count 5 --workers 12
```

扩到全部 20 个种子时使用相同的输出目录，可复用已完成运行：

```bash
python -u run_experiment.py --output results/formal --workers 12
```

--workers 控制同时运行多少个独立优化任务。每个任务使用一个数值计算线程，批大小固定为 32。
查看逐批进度：

```bash
python watch_progress.py results/formal --once
```

progress.md 和 progress.csv 显示五种方法的逐批进展。只跑前 5 个种子时，剩余种子的任务
显示为排队。summary.csv 汇总完整运行，runs/<run>/trace.csv 保存 HF/LF 次数、计费成本、
信赖域长度和当前最优 regret。退出优化程序时使用 Ctrl+C，进程会在写完当前批次检查点后
停止。使用同一命令与输出目录可以续跑。

需要在服务器检查依赖时，可用独立种子和 64 次 HF 预算做一次短测，共 18 次运行：

```bash
python -u run_experiment.py --mode smoke --output results/smoke --workers 4
```

