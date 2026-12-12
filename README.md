# Rayleigh 波频散正演与 PSO 反演

本仓库提供基阶 Rayleigh 波正演与 PSO 反演。默认使用相速度，CPU 和混合 CUDA 路径还支持相速度和群速度联合反演。常规模型用 13 个参数生成 301 层弹性结构，Shen 模型用 14 个参数生成 401 层。新建求解器使用两个 64 单元隐藏层的 Local Guide，并启用 Global Guide 和双回放。网络以 FP32 预测求根窗口并在线更新。每个粒子均做物理求根，保留有序搜索、`1e-10` 精修和回退。CPU 用 FP64，混合 CUDA 按设备使用补偿精度或原生 FP64。

0.2.0 仅保留 [轻量在线训练](#低开销在线训练与联合正演)。联合反演默认用解析群速度，异常时自动回退到 Richardson 差分。升级后重新构建原生库。旧训练策略参数已停用，读取旧检查点时仍可继承匹配的权重和 Adam 状态。

[单格点与原版 disba 的分项计时](VALIDATION.md#单格点与原版-disba-的分项计时) 使用相同的 10 万个模型预算，测得原版 disba 用时 233.895 秒，CPU 用时 9.217 秒，混合 CUDA 用时 3.722 秒。

## CPU 快速入门

使用 Linux x86-64、Python 3.10 或更新版本，以及支持 C++17 和 OpenMP 的 GCC。请从仓库根目录运行。下面的短例用 64 粒子与 8 代。常规反演默认用 1024 粒子、100 代和 8 个 CPU 求根线程。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
rayleigh-pso build --backend cpu
python examples/prepare.py --output runs/example-inputs

rayleigh-pso forward --input runs/example-inputs/proposals.npz \
  --output runs/forward
rayleigh-pso invert --input runs/example-inputs/lvz.npz \
  --particles 64 --iterations 8 --output runs/lvz
rayleigh-pso route --manifest runs/example-inputs/sites.json \
  --particles 64 --iterations 8 --output runs/route
```

示例包含单调、低速层、软表层三种结构，参考频散由独立 Dunkin 正演生成。示例脚本加入固定种子的高斯噪声，并另生成用于连续正演的 8 批模型。Local Guide 以已完成物理正演的模型数计数，根据种群大小、计划代数和已有权重确定更新间隔。以 64 粒子、8 代为例，冷启动时两代共 128 个模型，有有效反馈就可完成首次拟合，随后各代可使用引导。

冷启动时优先拟合。窗口回退比例超过 6% 时提高更新频率，回落至 4% 或更低后恢复常规预算。每次更新留出部分物理行校准窗口。未用完的模型计数和反馈可跨 PSO、格点及检查点续接。

仅接受当前的 `efficient` 训练策略。新模型使用 `64x2`，无需指定训练选项。历史检查点按保存的网络尺寸加载，续训统一使用新预算。想让曾使用其他尺寸的任务也采用 2×64，可不传检查点，从头训练。

可把已有频散网格匹配的 PSO 检查点作为初始状态。以下命令从单格示例保存的权重、Adam 状态和区间校准开始，重新初始化粒子与随机流。

```bash
rayleigh-pso invert --input runs/example-inputs/lvz.npz \
  --checkpoint runs/lvz/guide_after.pt --seed 2026 \
  --particles 64 --iterations 8 --output runs/lvz-warm
```

## 低开销在线训练与联合正演

默认优先减少频散方程求值和在线训练量，关闭额外 CUDA 周期试算。下面的单格点示例采用 Shen 先验、100 粒子和 100 代。评估引导算法自身的贡献时，各组应使用相同的群速度算法。

```bash
rayleigh-pso build --backend cpu --prior shen2016
rayleigh-pso invert --input phase.npz --group-input group.npz --prior shen2016 \
  --particles 100 --iterations 100 --seed 2068 --workers 16 --output runs/shen-efficient-cpu

rayleigh-pso build --backend cuda --arch 86 --prior shen2016
rayleigh-pso invert --backend cuda --input phase.npz --group-input group.npz --prior shen2016 \
  --particles 100 --iterations 100 --seed 2068 --workers 4 --output runs/shen-efficient-cuda
```

- **局部网络** 冷启动默认用 2×64 隐藏层，Shen 模型的 MLP 参数量从 22,562 降至 6,786。模型位移在各周期相同，按周期拟合的线性项直接修正 MLP 残差。拟合用带正则项的最小二乘，只有留出行上的首周期、全曲线和相邻增量综合误差下降超过 2% 才使用。检查点保存这项校正。恢复已有检查点时沿用已保存的网络尺寸。
- **更新频率** 冷启动、回退较多、稳定时分别使用 3、2、1 步 Adam。每次最多取 80 行，稳定后最多 48 行。稳定间隔为计划模型数的五分之一，至少 3,072 个模型。Global Guide 首次最多训练 32 步，此后每次最多 4 步。冻结与续训沿用 `--frozen`、`--checkpoint`。
- **相速度** 第二代可先用深度加权的速度变化估计中心。较大位移允许较宽的外层窗口。混合 CUDA 联合反演会针对首周期检查低速侧的 8 个采样点、下端和上端，再按 5 m/s 步长找首个变号区间。校验失败时从速度下限扫描。
- **可选 GPU 试算** 在 CPU 回退耗时较长时，可以为 efficient 联合反演加 `--cuda-preview`。部分后续周期在 GPU 上最多试算 8 次，需要收敛到物理根或窄变号区间，且与已求物理根的相邻周期增量偏差在 8 m/s 内才可复用。拒绝的试算仍计入总求值。
- **群速度** CPU 默认在一次 FP64 传播中同时计算对数相速度和对数角频率的偏导。靠近半空间截止、层参数超出级数适用范围、相根残差偏大或导数条件差时回退到 Richardson 差分。CUDA 默认使用 FP32 解析导数。命令行用 `--no-cpu-group-analytic` 或 `--no-cuda-group-analytic` 单独切换到差分复核。

Python 的 `GuidedForward` 及 `from_observation` 默认按设备选择解析导数。显式给出 `cpu_group_analytic=False` 或 `cuda_group_analytic=False` 可使用差分。`PackedGroupVelocity` 默认先精修外部相根，再计算 FP64 解析群速度。已精修的根可设 `polish=False`，独立差分参考用 `analytic=False`。计数 `group_evaluations` 把每次双偏导传播计为一次，回退时追加所有差分求值。各类求值成本不同，选配置时还应查看墙钟和最优解的独立复评。

## CUDA

准备能识别设备的 CUDA 版 PyTorch 和包含 NVCC 的 CUDA Toolkit。A800 对应 `sm_80`，RTX 3060 对应 `sm_86`，RTX 5050 对应 `sm_120`。RTX 5050 使用支持 `sm_120` 的 CUDA Toolkit 12.8 或更新版本。通过 `CUDA_VISIBLE_DEVICES` 指定设备。

```bash
# 在相应设备和工具链上选择构建目标，也可以在同一目录存放多个库
rayleigh-pso build --backend cuda --arch 80
rayleigh-pso build --backend cuda --arch 120
rayleigh-pso invert --backend cuda --input runs/example-inputs/lvz.npz \
  --particles 64 --iterations 8 --output runs/lvz-cuda
```

构建与运行默认使用当前目录的 `build/native`。在其他目录工作时，给相关命令传入同一个 `--native-dir`。可用 `--cxx` 和 `--nvcc` 指定编译器，用 `--cuda-threads` 设置每块线程数，默认 16。

RTX 3060 在 WSL2 上可在同一目录构建 CPU 库和 `sm_86` 库。当周期网格位于 6–1000 秒内时，这两份库可共同启用混合路径。网络预测的中心和误差范围用于初始化 GPU 上的 FP64 局部搜索，候选根由 FP64 符号括区确认。首代和需要有序搜索的周期由 CPU 求解。`--workers` 控制这部分 CPU 求解的线程数，下例使用 16 线程。

```bash
rayleigh-pso build --backend cpu
rayleigh-pso build --backend cuda --arch 86
rayleigh-pso invert --backend cuda --cuda-threads 64 --workers 16 --replay both \
  --input runs/example-inputs/lvz.npz --output runs/lvz-sm86
```

`--cuda-resident` 将分层、网络推理和训练、频散求根及 PSO 更新的数值计算放在 GPU。未完成的曲线进入设备端工作队列，按速度步长搜索并完成 FP64 精修。该模式只需构建 CUDA 库，CPU 负责提交计算和保存结果。

```bash
rayleigh-pso build --backend cuda --arch 86 --native-dir build/resident
rayleigh-pso invert --backend cuda --cuda-resident --native-dir build/resident \
  --cuda-threads 64 --replay both --input runs/example-inputs/lvz.npz --output runs/lvz-resident
```

## 首代引导与跨格点回放

`--replay local` 为 Local Guide 混合当前格点反馈与跨格点回放。`--replay both` 同时训练 Global Guide。在每个格点的第一代，已校准的 Global Guide 从当前模型预测整条曲线的搜索中心和半宽。全局网络用回放的物理根拟合二阶残差校正。校正须在独立样本上降低首周期误差的第 90 百分位，并通过相邻周期增量误差检查。检查点记录校正系数和窗口校准参数。

第 2–8 代的全局预测使用上一代物理根修正位置接近的模型，并与 Local Guide 的预测融合。融合权重根据模型移动量和已求出的根更新，随代数逐步交由 Local Guide。每代使用 FP64 内核完成实际求根和回退。

CPU 和 CUDA 驻留路径的 Local Guide 按模型变化量缩放局部预测，并在训练中使用反向配对样本及周期方向的斜率损失。CPU 还复用引导所需的特征与诊断缓冲区，符合并行条件的大批量推理会分给 4 个线程。

从空库启动时，首个格点的第一代用无提示物理搜索产生训练样本。训练时按种群大小将每条轨迹首代收集的全局标签限制在最多 32–256 行。累计完成至少 2,048 个物理模型且有至少 4 行独立校准样本后，Global Guide 在轨迹结束时训练 8–32 步。此后每累计 102,400 个模型且收到新标签时更新 4 步，每步最多使用 128 个模型。引导就绪后，每个新格点首代留出一部分粒子继续收集无提示标签。检查点保存两条分支、训练预算、校准状态和回放池。省略 `--replay` 时从已有检查点恢复模式，新建求解器默认使用 `both`。显式的 `--replay off` 会记录在新检查点中。

```bash
rayleigh-pso route --manifest runs/example-inputs/sites.json --order input \
  --replay both --particles 64 --iterations 8 --output runs/replay-route

rayleigh-pso invert --input runs/example-inputs/lvz.npz \
  --checkpoint runs/replay-route/soft/guide_after.pt --frozen \
  --particles 64 --iterations 8 --output runs/lvz-frozen
```

`--frozen` 固定权重、优化器、回放和校准状态，同时保留当前格点内的粒子历史。冻结盲测应从同一训练快照分别启动各留出格点。`examples/benchmark_replay.py` 支持 `audit`、`route`、`blind` 和 `all`。其清单在普通 `site` 与 `input` 之外为每格指定 `seed`，可用 `sha256` 核对观测文件。`blind` 使用 `--holdout` 指定保留格点，并按其余格点的原始种子顺序挑选训练格点。

## 输入与输出

| 入口 | 输入 |
|---|---|
| `forward` | NPZ 中的 `periods[T]` 和 `theta[B,P]` 或 `theta[G,B,P]`。默认模型的 `P=13`，`shen2016` 的 `P=14`。连续批次的同一行表示同一模型轨迹 |
| `invert` | NPZ 中等长的 `periods`、`observed`、`sigma`，分别为周期、观测相速度和测量标准差 |
| `route` | JSON 数组，每项包含格点 ID `site` 和 NPZ 路径 `input`，相对路径以清单所在目录为基准 |

周期以秒计，按严格升序提供。速度、厚度与密度分别用 km/s、km 与 g/cm³。默认模型上部是 300 个各厚 0.5 km 的有限层，末行为半空间。归一化参数均在 `[0,1]` 内，顺序和先验边界见 `rayleigh_pso.models`。反演会跳过非有限观测及无正测量误差的周期。任一有效观测周期缺根时，该粒子的代价为无穷。有效位采用有序基阶物理根和亚半空间速度筛选。

正演的 NPZ 可另带 `group_periods`，这些周期须包含在 `periods` 中。输出增加 `u` 和 `group_valid`。单格点反演可用 `invert --group-input group.npz` 加入群速度，文件同样包含 `periods`、`observed` 和 `sigma`。联合 WRMS 对相速度和群速度各观测点按各自标准差归一化后一起计算，轨迹另存 `best_u` 及两个分量的 WRMS。

安装 `disba==0.7.0` 并构建当前版本的 CPU 库后，可在联合反演中加 `--disba-phase`。相速度使用原版 disba 的输出，包内的群速度内核在原相速度附近验证有符号括区并精修供求导使用的根。Python 可用 `rayleigh_pso.disba_forward.DisbaGroupForward` 批量调用。该模式的方程求值计数覆盖局部精修和群速度求导，原版 disba 相速度搜索另行计时。

`--prior shen2016` 使用 Shen 等在中国大陆采用的 14 参数分层结构。沉积层由厚度和顶底 $V_S$ 定义。结晶地壳由厚度和五个三次 B 样条系数定义。地幔从 Moho 延伸至 200 km，使用五个三次 B 样条系数，下接半空间。两个界面都保留正速度跳变，结晶地壳 $V_S$ 随深度单调不减。实验采用统一的宽先验边界和弹性正演。构建命令为 `rayleigh-pso build --backend cpu --prior shen2016`，在 `invert` 或 `forward` 中同样指定 `--prior shen2016`。 [Shen 等（2016）第 4 节](https://doi.org/10.1093/gji/ggw175)

频散排序保留清单首格。两点逐周期相速度差除以 `sqrt(sigma_a² + sigma_b²)` 后取均方根，再用最近邻和 2-opt 生成顺序。此模式要求各格的有效周期完全相同。`--order input` 按给定顺序访问，地理路线可直接写进清单。若该模式下各格周期不同，正演和校准使用周期并集，各格拟合使用自己的有效周期。两种顺序均按清单原序分配格点种子，格内更新，格间继承权重、优化器和校准。

- `forward.npz` 保存每批相速度 `c`、有效位 `valid`、方程求值次数 `n_eval`、回退与提示槽计数以及分项用时。
- `trajectory.npz` 保存逐代 `best_theta`、`best_c`、`best_cost`、有效粒子数、方程求值与回退计数。用 `full_layers(best_theta[-1], prior=prior)` 可重建最优弹性模型。
- `summary.json` 记录模型数、检查点指纹、网络架构和分项耗时。`transfer.global_residual_ready` 标记全局残差校正的状态。反演摘要还记录最优 WRMS 和控制随机流指纹。正演计时包含特征、窗口推断、物理求根和反馈行选择。`training_s` 包括收集反馈后的训练调度、回放及轨迹结束时的拟合。`training.updates` 是本轨迹的局部更新次数，`training.fit_models` 累计各次局部拟合的输入行数，计入回放行并扣除留出的校准行。全局训练步数见 `training.global_optimizer_steps`。
- `guide_after.pt` 保存离站状态。检查点的周期须与求解器周期网格一致。`route.json` 记录实际访问顺序、各格种子和已完成格点。每个结果使用新目录，完整输出以 `summary.json` 为标志。

## Python API 与测试

```python
from rayleigh_pso.forward import GuidedForward
from rayleigh_pso.inversion import Observation, invert

obs = Observation.load("runs/example-inputs/lvz.npz")
solver = GuidedForward.from_observation(obs, workers=8, seed=2025)
result = invert(solver, obs, particles=64, iterations=8, seed=2025)
print(result.summary["best_wrms"])
```

`GuidedForward.from_observation()` 也接受 `JointObservation(phase, group)`，自动使用两组有效周期的并集。`GuidedForward.solve(theta)` 正演一个模型批次并收集在线反馈。`finish()` 完成已达到预算的 Global Guide 更新并保留 Local Guide 的反馈余量。手动逐批正演时可用 `reset_history(iterations=G)` 开始一条含 G 批的独立轨迹，省略代数时按 64 代估算预算。`invert()` 和 `invert_route()` 自动传入实际代数。

单次无提示复算可用 `solve_physical(models, periods, prior=prior)`。在相同周期网格上连续复算时，创建一个 `PhysicalForward(periods, prior=prior)` 并重复调用 `solve(models)` 可复用原生库和批次缓冲区。两个入口都接收 `full_layers(theta, prior=prior)` 生成的弹性模型。

## 与原版 disba 的单格点实测

使用 [benchmark_single_site.py](examples/benchmark_single_site.py) 在同一格点分别运行三种方法。每组默认 10 个独立种群合成一批，每个种群 100 粒子、100 代，共 10 万模型。网格 JSON 格式见下文。先构建 Shen CPU 库和与设备匹配的 CUDA 库。使用 disba 0.7.0 的原版相速度及群速度接口作为基线。

```bash
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/benchmark_single_site.py --grid grid.json --method disba --reference-dir build/native --output runs/stock10
python examples/benchmark_single_site.py --grid grid.json --method cpu --reference-dir build/native --compare runs/stock10 --output runs/cpu10
python examples/benchmark_single_site.py --grid grid.json --method cuda --reference-dir build/native --compare runs/stock10 --output runs/cuda10
```

各组使用独立输出目录。需要调整并行资源时，三组均传入相同的 `--workers`。脚本核对格点、观测、区域先验、CPU 可用集合、种子和随机控制指纹，并用无提示 FP64 相根与 Richardson 群速度统一复评。单次实测为 `wall_s`，`estimated_million_s` 按模型数线性外推。详细口径见 [分项计时](VALIDATION.md#单格点与原版-disba-的分项计时)。

常规 CPU 与混合 CUDA 的反演摘要也提供 `wall_breakdown_s`。其中 `guide_s` 包含特征、窗口推理与融合，`feedback_s` 为历史、样本选择与逐粒子修正，`training_s` 包括回放和两类网络更新。`group_wall_s` 仅计主线程提交和实际等待。设备事件与训练可能重叠，不能将 `group_s` 再加到总时间。

### 对比 disba 群速度步长

`--disba-dt` 只调整原版 `GroupDispersion` 的相对频率步长，省略时用 0.025。两类速度的 `dc` 均维持 0.005 km/s。下面在同一格点上用种子 2070 单独运行一个 100 粒子、100 代的种群。每组分别预热，在同一台机器上顺序测量。`tuned` 采用前次步长试验中误差最低的 0.0125。该选择依赖格点与模型。

```bash
job=runs/dt2070
common=(--grid grid.json --site 112_29 --seed-start 2070 --workers 24 --batch 1 --restarts 1 --native-dir build/native --reference-dir build/native)
python examples/benchmark_single_site.py "${common[@]}" --method disba --disba-dt 0.0125 --output "$job/tuned"
python examples/benchmark_single_site.py "${common[@]}" --method disba --compare "$job/tuned" --output "$job/stock"
python examples/benchmark_single_site.py "${common[@]}" --method cpu --compare "$job/tuned" --output "$job/cpu"
python examples/benchmark_single_site.py "${common[@]}" --method cuda --compare "$job/tuned" --output "$job/cuda"
python examples/compare_disba_steps.py --grid grid.json --root "$job" --native-dir build/native
```

最后一条命令在原版 disba 环境执行。它逐一核对随机控制、观测、参数范围及搜索得分，输出 `comparison.json` 与 `result_models.npz`。前者记录误差和模型差异，后者含参数、Vs 剖面、相群速度及各代最优得分。详见[单种群实测](VALIDATION.md#单种群反演与-disba-步长对照)。

### 复核反演模型的群速度

[复核脚本](examples/check_winner_groups.py) 读取上面三组目录的 `batch-000.npz` 和 `batch-000.json`，不再执行 PSO。先在 CUDA 环境运行第一条命令，再在装有原版 disba 0.7.0 的 CPU 环境运行第二条。只复核 CPU 时，可直接运行第二条并去掉 `--cuda-results` 及其文件名。

```bash
python examples/check_winner_groups.py --grid grid.json --disba runs/stock10 --cpu runs/cpu10 --cuda runs/cuda10 --output runs/winner_groups --cuda-only
python examples/check_winner_groups.py --grid grid.json --disba runs/stock10 --cpu runs/cpu10 --cuda runs/cuda10 --output runs/winner_groups --cuda-results runs/winner_groups/cuda.npz
```

`summary.json` 分别给出同一模型上各算法的误差、不同模型用同一参考算法得到的差异、步长试验和 WRMS 排序。速度差单位为 m/s。`curves.npz` 中的速度单位为 km/s，行按 disba、CPU、CUDA 三组排列，组内顺序与 `seeds` 一致。`raw` 和 `precise` 的第二维对应 `steps` 中的相对频率步长。详见[群速度复核结果](VALIDATION.md#反演模型的群速度复核)。

## 相群联合反演对照

以下历史复现脚本采用 disba 相速度加包内群速度。全原版 disba 对照请用上节脚本。

112°E、29°N 的复现示例使用 `disba==0.7.0` 和 Matplotlib。将作者发布的相速度和群速度整理到 `runs/shen/inputs/observation.npz`。每组使用 `phase_` 或 `group_` 前缀，分别保存等长的 `periods`、`observed` 和 `sigma`。同一文件中的 `depth`、`vs` 和 `vs_sigma` 用于绘制发布剖面。将原始 `112_29.mod` 保存为 `inputs/shen-112_29.mod`，并在 `inputs/source.json` 中记录 `model_member`、`model_sha256` 和 `doi`。[Shen 等（2016）](https://doi.org/10.1093/gji/ggw175)

```bash
rayleigh-pso build --backend cpu --prior shen2016
python examples/benchmark_shen_joint.py --input runs/shen/inputs/observation.npz --output runs/shen/result
python examples/predict_shen_reference.py --run-dir runs/shen --native-dir build/native
python examples/plot_shen_joint_comparison.py --run-dir runs/shen --selection best
```

绘图可通过 `--selection median` 选取按联合 WRMS 排序居中的完整模型。不确定度取各组重启最优模型的逐深度样本标准差。Shen 的频散预测由发布的 $V_S$ 剖面经弹性正演得到。

### CUDA 相群联合反演

在同一个 `--native-dir` 构建与先验匹配的 CPU 和 CUDA 库。GPU 执行首周期的有序括区、NN 引导的局部求根和群速度计算。CPU 保留有序搜索回退、引导训练和 PSO 更新。RTX 5050 示例使用 `sm_120`。

```bash
rayleigh-pso build --backend cpu --prior shen2016
rayleigh-pso build --backend cuda --arch 120 --prior shen2016
rayleigh-pso invert --backend cuda --prior shen2016 --input phase.npz --group-input group.npz \
  --particles 100 --iterations 100 --seed 2068 --replay both --workers 16 \
  --torch-threads 4 --cuda-threads 32 --output runs/shen-joint-cuda
```

CUDA 默认用 FP32 解析导数计算群速度，近截止或导数条件较差时回退到 Richardson 差分。Shen 的 `sm_80` 构建用原生 FP64 做局部括区和群速度差分，其余构建用补偿精度。解析导数的微小群速度偏差可能改变粒子轨迹。精度复核可用 `--no-cuda-group-analytic`。[同机反演计时与 FP64 复核](VALIDATION.md)

Shen 的 `sm_80` 相群混合路径会将归一化粒子参数传到 CUDA，在设备上生成弹性分层及求根系数，并在批量大小相同的重启间复用 CUDA 工作缓冲区。CPU 有序回退继续使用本机弹性分层。

重复调用 `invert()` 并更换 `seed` 可在同一求解器上运行独立的 PSO，沿用训练状态。调用 `invert(..., capture_final=True)` 可额外保留最后一代全部粒子的参数、预测曲线、有效位和 WRMS。

通过 `invert_batch()` 可以在每代把多个独立种群的模型交给一次正演。每个种群各自更新粒子和最优值，同组反馈更新共享的引导网络。逐代最佳模型和 WRMS 的第 2 轴对应输入种子，方程求值与计时按组统计。混合 CUDA 求解器默认将 Local Guide 推理放到 CUDA，在线训练和有序求根回退在 CPU 执行。可用 `--no-cuda-guide` 将推理移回 CPU。

```python
import numpy as np
from rayleigh_pso.forward import GuidedForward
from rayleigh_pso.inversion import JointObservation, Observation, invert_batch

obs = JointObservation(Observation.load("phase.npz"), Observation.load("group.npz"))
solver = GuidedForward.from_observation(
    obs, backend="cuda", prior="shen2016", replay="both", workers=8, cuda_threads=32, cuda_guide=True,
)
winners = []
for first_seed in range(2068, 2168, 10):
    run = invert_batch(solver, obs, range(first_seed, first_seed + 10), particles=100, iterations=100)
    winners.append(run.trajectory["best_theta"][-1])
winning_models = np.concatenate(winners)
```

多格点计时和逐种子复评可用 [benchmark_shen_batch.py](examples/benchmark_shen_batch.py)。输入 JSON 的 `sites` 数组中，每个对象包含 `site`、`seed_start`、14×2 的 `parameter_bounds`，以及 `phase`、`group` 两个观测数组。每行观测依次为周期、速度、标准差。每个 CUDA 流独立维护网络和回放。下例使用双流各 4 个 CPU 工作线程，每批最多 8 个重启。可将 `--reference-dir` 指向单独构建的基线 CPU 库。

```bash
OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python examples/benchmark_shen_batch.py --grid grid.json --sites 112_29 \
  --native-dir build/native --reference-dir build/native --backend cuda \
  --restarts 10 \
  --streams 2 --workers 4 --batch 8 --output runs/benchmark-efficient
```

脚本先独立预热。每个格点输出 JSON 计时、求值数和训练统计，以及 NPZ 格式的重启种子、随机控制指纹、优胜模型、搜索得分和无引导 CPU 复评得分。每次更改 `--output` 以保留各组结果。

可以通过 `--guide-control` 分离各部分贡献。各组使用相同的物理求根内核和群速度算法，均包含全部求值与回退。使用多个重启批次，后续批次才有机会利用已训练的全局网络。

| 选项 | 参与求根窗口预测的部分 |
|---|---|
| `depth` | 深度加权预测与位移窗口 |
| `calibrated` | 在深度预测上增加窗口校准与逐粒子递推最小二乘 |
| `local` | 继续增加局部网络和通过留出检验的线性校正 |
| `both`（默认） | 增加跨批次全局网络与可选二次残差校正 |

用 [benchmark_fixed_trajectories.py](examples/benchmark_fixed_trajectories.py) 可在同一批粒子上单独比较相速度求根。脚本先记录默认相群联合反演的全部归一化模型，再依次交给各方法。重放只计算相速度，保留每个种群的输入指纹、各阶段求值、训练耗时、有效位和最大相根差。加 `--local-ablation` 后，还会比较仅用校准与逐粒子递推最小二乘修正的方案，以及在此基础上加入 Local Guide 的方案。

```bash
python examples/benchmark_fixed_trajectories.py --grid grid.json \
  --sites 112_29 90_32 85_40 115_37 105_30 --restarts 2 --workers 16 \
  --native-dir build/native --reference-dir build/reference --local-ablation \
  --output runs/fixed-trajectories
```

上例假定在 `build/reference` 保留了基线 Shen CPU 库。若仅比较引导策略，两个目录都可指向同一份 CPU 库。

```bash
python -m unittest discover -s tests -v
```

测试会在临时目录编译 CPU 库，核对解析半空间、提示与无提示求根、相群速度联合 WRMS、PSO 可复现性及训练状态继承。见 [CPU 与 CUDA 验收记录](VALIDATION.md)和 [第三方源码与许可说明](THIRD_PARTY_NOTICES.md)。
