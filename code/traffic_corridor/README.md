# BBOT v29 · 第 4.3–4.5 节交通仿真实验

在 BO4Mob 的 1ramp 和 2corridor 上重新生成交通仿真结果。HF 沿用并行 demo 的行程 XML 写入及 SUMO 输出设置。正式实验使用 20 个配对优化种子（2026112001–2026112020），SUMO 种子固定为 0。

| 小节 | 算例 | 比较设置 | HF 上限（含初始化） | 运行数 |
|---|---|---|---:|---:|
| 4.3 OD 估计和实际耗时 | 1ramp、2corridor | BBOT、KB、CL-min、CL-max、Vanilla BO、Random Search、SAASBO、TuRBO-TS、parallel MF-MES | 110/320（初始 10/20） | 360 |
| 4.4 消融 | 2corridor | BBOT-HF、BBOT-mean、BBOT-mean-variance、BBOT，q=32 | 320（初始 20） | 80 |
| 4.5 批大小 | 2corridor | 标准 LF，q=2、4、8、16、32，仿真槽位等于 q | 320（初始 20） | 100 |
| 4.5 LF 模型 | 2corridor | q=32，分别用 5 m、7.5 m 间距或无存储上限 | 320（初始 20） | 60 |

4.3 的同一批运行同时产生按 HF 次数、计费成本和实际时间对齐的结果。固定批次和 Random Search 最多用 32 个仿真槽位，parallel MF-MES 在 32 个槽位内异步调度。计时从初始化开始，包括 GP 拟合、选点和 HF/LF 评价。时间曲线使用各时刻已交给优化器的最优 HF NRMSE。4.3 只需运行一遍即可生成全部性能和用时结果。

同一输出目录内，完全相同的算例、算法配置和种子运行一次。4.4、4.5 和 4.3 共用本包新生成的 2corridor 标准 LF q=32 BBOT 组。4.5 有 140 个独立运行，全包共 **540 个独立运行，135,000 次 HF 和 68,400 次 LF**。BBOT 系列使用 LF 时，LF 上限等于各自的 HF 上限。parallel MF-MES 对两种保真度分别使用同样的上限。

正式离线验证先为每个路网生成 128 对标准 HF–LF 评价。4.5 在相同的 128 个 2corridor OD 点上评价两种替代 LF，共享这些点的标准 HF 结果。每个 LF 配置使用前 96 对拟合误差 GP，在后 32 对报告修正前后 RMSE，并记录 Pearson、Spearman 和单次耗时。全包额外离线计算为 256 次 HF 和 512 次 LF。

## 环境与启动

进入解压后的目录。使用 Python 3.10 或 3.11、CPU 版 PyTorch，以及同一套 SUMO 1.12.0 的 `sumo` 和 `od2trips`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.8.0+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run_sections.py --plan
```

如果 SUMO 未加入 PATH，给运行命令加 `--sumo-bin /path/to/sumo/bin`。`--scratch /path/to/scratch` 可指定服务器本地临时磁盘，默认使用输出目录的 `sumo_tmp`。

```bash
python -u run_sections.py --mode smoke --output results/smoke
python -u run_sections.py --check-parallel --output results/preflight
```

短测使用独立种子、4 次初始 HF 和 2 次后续 HF。并发检查在每张路网上试跑 32 个 HF 任务，耗时单独记录在 `parallel_preflight.csv`。正式计时建议保持默认 `--workers 1`，每次运行一组完整优化，每组的仿真槽位由实验设置决定。

可以一次跑完，或按章执行。各条命令使用同一个输出目录时，请依次运行。

```bash
python -u run_sections.py --section 4.3 --output results/formal
python -u run_sections.py --section 4.4 --output results/formal
python -u run_sections.py --section 4.5 --output results/formal
```

省略 `--section` 即执行全包。加 `--seed-count 1` 可先完成第一组配对种子，去掉后同目录续跑剩余种子。后台运行示例：

```bash
mkdir -p results
nohup .venv/bin/python -u run_sections.py --output results/formal > results/formal.log 2>&1 < /dev/null &
echo $! > results/formal.pid
```

Ctrl+C 或向启动 PID 发送 TERM 可在当前工作保存检查点后停止。同目录、同运行模式重启即可接续。

## 进度与结果

- `progress.md` 和 `progress.csv` 记录当前实验、种子、批次、HF/LF 和最佳 NRMSE。
- `summary_4_3.csv` 等文件汇总各节已完成组。每组的逐批数据在 `runs/<run>/trace.csv`，最优解的模拟和观测计数在 `best_link_counts.csv`。
- `curves_4_3.csv` 输出同一 HF 次数、计费成本和实际时间下的 NRMSE 中位数和四分位数。`time_to_hf_4_3.csv` 记录各次运行首次达到共同 HF 次数的时间。`paired_final_hf_4_3.csv` 给出 BBOT 对各方法在最终 HF 预算的配对差异和 bootstrap 区间。
- 如果已预设各路网的 NRMSE 目标，运行时可以对每个算例传一次 `--target CASE=NRMSE`。也可在运行后用同一输出、范围和目标加 `--summarize-only` 生成 `time_to_target_4_3.csv` 与 `time_to_target_4_5.csv`。结果包含达标率和实际达标组的首次观测时间。
- `paired_ablation.csv` 汇总 4.4 的配对差异。`lf_validation/2corridor_configurations.json` 比较 4.5 的三种 LF。`curves_4_4.csv` 和 `curves_4_5.csv` 保存各自的汇总轨迹。
