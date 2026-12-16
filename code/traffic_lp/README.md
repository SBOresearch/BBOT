# BBOT 第 4.2.3 节交通对比：Local Penalization

此包补跑 LP（Local Penalization）基线。两张 BO4Mob 路网的配置、路径、PeMS 计数和 SUMO 1.12.0 评价流程沿用交通主实验。

| 算例 | OD 维数 | 每次初始 HF | 每次总 HF | 每批 | 优化种子数 | 同时运行的优化组 |
|---|---:|---:|---:|---:|---:|---:|
| 2corridor | 21 | 20 | 320 | 32 | 20 | 1 |
| 3junction | 44 | 30 | 830 | 32 | 20 | 2 |

正式模式的优化种子为 2026112001–2026112020，SUMO 种子为 0。每个种子用与既有交通主实验相同的 Sobol 初始化生成规则，初始评价记入 HF 预算和实际用时。全包共 40 次优化运行、23,000 次 HF 评价、0 次 LF 和 0 次额外离线评价。

LP 延用正式合成函数包的局部惩罚。在全局归一化搜索域中，每批用已完成的 HF 结果拟合一次 Matérn-5/2 GP，并从预测均值的梯度估计 Lipschitz 常数。批内第一个点按 EI 选择。后续点最大化 EI 与各个已选点局部惩罚因子的乘积，使用对数形式计算。批内保持 GP 固定，选完后统一交给 SUMO。候选 OD 按交通主实验规则取到 0.1 车辆并排除重复值。

## 启动

需要 Python 3.10 或 3.11 和 SUMO 1.12.0（sumo、od2trips）。如果已有服务器的交通实验环境，可以直接在该环境运行。本补跑包的 Python 依赖为 NumPy、SciPy 和 pandas。

```powershell
python -m pip install -r requirements.txt
python run_lp.py --plan
python -u run_lp.py --output results/formal --sumo-bin "D:/path/to/sumo-1.12.0/bin"
```

SUMO 已加入 PATH 时，可省略 `--sumo-bin`。默认写入输出目录下的 `sumo_tmp` 作为临时仿真目录，也可用 `--scratch` 指定服务器本地临时盘。默认先运行 2corridor，再运行 3junction。每次优化最多同时启动 32 个 SUMO 任务。单个正式种子的 HF 初始化和全部后续批次算作一次优化运行。

- `--mode smoke --output results/smoke` 每张路网只跑 6 次 HF，使用独立测试种子。
- `--seed-count 1` 可先跑正式种子 2026112001。在相同软件和输出目录下，去掉该参数续跑剩余种子。
- 如需只跑一张路网，加 `--cases 2corridor` 或 `--cases 3junction`。
- Ctrl+C（或发送 TERM）会在当前批次完成并保存后停止。用同一命令和输出目录可以续跑。

## 进度和结果

- `results/formal/progress.md` 和 `progress.csv` 约每 5 秒刷新，默认同时列出两张路网的逐种子进度。
- `summary_4_3.csv`、`curves_4_3.csv` 沿用既有结果档案的字段，可据此与以前的方法合并。曲线覆盖 HF 次数、计费成本和实际时间。
- `time_to_target_4_3.csv` 汇总 NRMSE 达到 0.070（2corridor）或 0.240（3junction）的次数和条件中位耗时。`time_to_target_runs_4_3.csv` 保存每个种子的达标结果。
- `runs/<run>/trace.csv` 保存逐批曲线。`best_link_counts.csv` 保存最终最优解的检测器计数。`checkpoint.json` 用于续跑。

