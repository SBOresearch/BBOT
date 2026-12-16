# BBOT 补充消融实验 · 2corridor

## 服务器启动

在原 2corridor 服务器环境解压并进入本目录。使用 SUMO 和 od2trips 1.12.0，两者都放入 PATH，或在仿真命令末尾加 `--sumo-bin /path/to/sumo/bin`。可复用旧实验的 Python 环境。新环境可使用 Python 3.10/3.11，然后执行 `python -m pip install -r requirements.txt`。

```bash
python run_ablation.py --plan
nohup python -u run_ablation.py --output results/formal > ablation.log 2>&1 < /dev/null &
```

打开 `results/formal/progress.md` 或 `progress.csv` 可看全部 60 组的当前阶段、已完成 HF/LF 次数和最佳 NRMSE。运行目录中的 `trace.csv` 记录每个已完成批次。一个种子内依次运行三种方法，然后进入下一个种子。每次只运行一个优化，正式实验最多并行 32 个 HF。

可选环境短测命令为 `python run_ablation.py --mode smoke --output results/smoke`。短测使用专用种子、q=4、每组 4 个初始 HF 加一批 4 个 HF。短测目录和正式结果分开。

使用 Ctrl+C 或向启动器发送 SIGTERM 可在当前批次保存后暂停。用相同命令和输出目录继续。异常结束后会从上一个完整批次恢复，未提交的批次会重新执行。每组的 failure.json 保存异常堆栈。模拟临时文件默认位于输出目录的 sumo_tmp，可用 --scratch 选择本地临时磁盘。

## 三组实验

| 方法 | 批内临时观测 | 给伪观测额外加入的误差项 | 每种子的 HF / LF |
|---|---|---|---|
| BBOT-HF-penalty | 当前临时 objective GP 的预测均值 | 无 | 320 / 0 |
| BBOT-raw-penalty | 标准 LF 模拟器的原始 NRMSE | 无 | 320 / 320 |
| BBOT-cov-penalty | LF 响应加 discrepancy GP 的预测均值 | 当前批内伪观测的联合潜在 discrepancy 后验协方差 | 320 / 320 |

三组沿用归一化输入、EI、位置惩罚、信赖域更新规则和标准 2corridor HF 配置。种子 2026112001–2026112020，每个种子共用初始 20 点 Sobol 设计，计入 320 HF。SUMO seed 为 0。两种 LF 方法使用 5 m jam spacing 的有限存储模型。费用折算系数来自旧服务器配对实验。三组共新增 19,200 HF 和 12,800 LF。

协方差版本在每批开始时用当前 restart 的已完成 HF−LF 对拟合误差 GP。每步从该 GP 提取新点与本批已有点的潜在误差协方差列，在目标原始单位下调用已有的增量 Cholesky 更新。HF 行与伪观测行的附加噪声交叉项为零。新点对角项含 objective GP 拟合噪声以及 discrepancy 潜在方差，误差 GP 的观测噪声不重复加入。本批的超参数、响应标准化尺度和 HF incumbent 固定。最终 NRMSE 只用已完成 HF。

## 配对统计

reference_2corridor.csv 是 BBOT_v29_sections4_3_to_4_5_results_20261122.zip 的正式 summary_4_4.csv，包含原论文四种设置各 20 个种子的逐次结果。程序只在统计阶段读入历史 NRMSE。各方法均从与旧实验一致的种子重新生成初始设计。代码包包含本算例的网络、路线、计数、配置和 BO4Mob 许可证。

正式运行结束或正常暂停时生成以下文件。停止后可用 `python run_ablation.py --output results/formal --summarize-only` 再生成一次。

- final_by_seed.csv 汇集历史和新增的逐种子结果，source 区分 archived 和 new。
- method_summary.csv 给出完成组数、最终 NRMSE 的均值和中位数。
- paired_differences.csv 和 paired_summary.csv 给出同一种子内的差值、均值和双侧 95% 百分位 bootstrap 区间。每项对比凑齐 20 对才报告区间，重抽 20,000 次。方向见 contrast 名称，负值表示前一方法的平均 NRMSE 较低。
- LF x penalty interaction 是 (BBOT − HF-penalty) − (BBOT-mean − BBOT-HF)。负值表示使用位置惩罚时，修正 LF 相对 HF-only 的误差降幅更大。旧数据与新数据的比较以相同 HF 预算下的最终 NRMSE 为主，elapsed_s 来自各自的服务器运行。
