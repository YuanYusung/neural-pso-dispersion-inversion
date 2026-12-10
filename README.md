# Rayleigh 波频散正演与 PSO 反演

本仓库提供基阶 Rayleigh 波正演与 PSO 反演。默认使用相速度，CPU 还支持相速度和群速度联合反演。PSO 使用 13 维沉积层、结晶地壳和地幔样条参数，将模型离散为 301 行弹性结构。默认 Local Guide 使用三个 96 单元隐藏层，第三层为残差层，使用上一批物理根和当前模型变化预测求根区间。每个粒子均进行 FP64 物理求根，包含有序括根、`1e-10` 精修和物理回退。网络预测和更新使用 FP32。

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

示例包含单调、低速层、软表层三种结构，参考频散由独立 Dunkin 正演生成。示例脚本加入固定种子的高斯噪声，并另生成用于连续正演的 8 批模型。默认启用自适应在线训练。Local Guide 以已完成物理正演的模型数计数，根据种群大小、计划代数和已有权重确定更新间隔。以 64 粒子、8 代为例，冷启动时两代共 128 个模型，有有效反馈就可完成首次拟合，随后各代可使用引导。

3×96 网络在冷启动和窗口回退偏多时使用较大的样本预算和 4 个 Adam 步。稳定时每次更新 2 步。更新时回退超过提示槽的 6% 会提高预算，回落至 4% 或更低时恢复常规预算。种群和计划代数决定实际更新间隔和样本量。以 1024 粒子、100 代为例，常规间隔为 10,240 个模型、每次最多 96 行，高预算时为 4,096 个模型、最多 128 行，回放最多占每次拟合输入的四分之一。每次更新保留一部分物理行校准窗口。未用完的模型计数和反馈可跨 PSO、格点及检查点续接。

通过 `--guide-architecture 64x2 --training-policy fixed` 可复现原网络和固定预算，每 16 个模型抽取一行，每累计 4,096 个模型且有有效反馈时更新 4 步。新检查点保存架构和训练策略。继续自适应训练时，旧格式的 2×64 检查点会自动扩展为 3×96，继承原权重、Adam 状态及回放。新增单元对初始预测的贡献为零。使用 `--frozen` 读取旧检查点时按原架构恢复。Python 入口接受 `guide_architecture` 和 `training_policy`。

可把已有频散网格匹配的 PSO 检查点作为初始状态。以下命令从单格示例保存的权重、Adam 状态和区间校准开始，重新初始化粒子与随机流。

```bash
rayleigh-pso invert --input runs/example-inputs/lvz.npz \
  --checkpoint runs/lvz/guide_after.pt --seed 2026 \
  --particles 64 --iterations 8 --output runs/lvz-warm
```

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

`--replay local` 为 Local Guide 混合当前格点反馈与跨格点回放。`--replay both` 同时训练 Global Guide。在每个格点的第一代，已校准的 Global Guide 从当前模型预测整条曲线的搜索中心和半宽。配合 3×96 Local Guide 时，全局网络用回放的物理根拟合二阶残差校正。校正须在独立样本上降低首周期误差的第 90 百分位，并通过相邻周期增量误差检查。检查点记录校正系数和窗口校准参数。

第 2–8 代的全局预测使用上一代物理根修正位置接近的模型，并与 Local Guide 的预测融合。融合权重根据模型移动量和已求出的根更新，随代数逐步交由 Local Guide。每代使用 FP64 内核完成实际求根和回退。

CPU 和 CUDA 驻留路径的 Local Guide 按模型变化量缩放局部预测，并在训练中使用反向配对样本及周期方向的斜率损失。CPU 还复用引导所需的特征与诊断缓冲区，符合并行条件的大批量推理会分给 4 个线程。

从空库启动时，首个格点的第一代用无提示物理搜索产生训练样本。自适应策略按种群大小将每条轨迹首代收集的全局标签限制在最多 32–256 行。累计完成至少 2,048 个物理模型且有至少 4 行独立校准样本后，Global Guide 在轨迹结束时训练 8–48 步。此后每累计 102,400 个模型且收到新标签时更新 8 步，每步最多使用 128 个模型。引导就绪后，每个新格点首代留出一部分粒子继续收集无提示标签。检查点保存两条分支、训练预算、校准状态和回放池。省略 `--replay` 时从已有检查点恢复模式，无回放状态的旧检查点与新建求解器默认使用 `off`。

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

CPU 正演的 NPZ 可另带 `group_periods`，这些周期须包含在 `periods` 中。输出增加 `u` 和 `group_valid`。单格点 CPU 反演可用 `invert --group-input group.npz` 加入群速度，文件同样包含 `periods`、`observed` 和 `sigma`。联合 WRMS 对相速度和群速度各观测点按各自标准差归一化后一起计算，轨迹另存 `best_u` 及两个分量的 WRMS。

安装 `disba==0.7.0` 并构建当前版本的 CPU 库后，可在联合反演中加 `--disba-phase`。相速度使用原版 disba 的输出，群速度内核在原相速度附近验证有符号括区并精修供求导使用的根。Python 可用 `rayleigh_pso.disba_forward.DisbaGroupForward` 批量调用。该模式的方程求值计数覆盖局部精修和群速度求导，原版 disba 相速度搜索另行计时。

CPU 的 `--prior shen2016` 使用 Shen 等在中国大陆采用的 14 参数分层结构。沉积层由厚度和顶底 $V_S$ 定义。结晶地壳由厚度和五个三次 B 样条系数定义。地幔从 Moho 延伸至 200 km，使用五个三次 B 样条系数，下接半空间。两个界面都保留正速度跳变，结晶地壳 $V_S$ 随深度单调不减。实验采用统一的宽先验边界和弹性正演。构建命令为 `rayleigh-pso build --backend cpu --prior shen2016`，在 `invert` 或 `forward` 中同样指定 `--prior shen2016`。 [Shen 等（2016）第 4 节](https://doi.org/10.1093/gji/ggw175)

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

## 相群联合反演对照

112°E、29°N 的复现示例使用 `disba==0.7.0` 和 Matplotlib。将作者发布的相速度和群速度整理到 `runs/shen/inputs/observation.npz`。每组使用 `phase_` 或 `group_` 前缀，分别保存等长的 `periods`、`observed` 和 `sigma`。同一文件中的 `depth`、`vs` 和 `vs_sigma` 用于绘制发布剖面。将原始 `112_29.mod` 保存为 `inputs/shen-112_29.mod`，并在 `inputs/source.json` 中记录 `model_member`、`model_sha256` 和 `doi`。[Shen 等（2016）](https://doi.org/10.1093/gji/ggw175)

```bash
rayleigh-pso build --backend cpu --prior shen2016
python examples/benchmark_shen_joint.py --input runs/shen/inputs/observation.npz --output runs/shen/result
python examples/predict_shen_reference.py --run-dir runs/shen --native-dir build/native
python examples/plot_shen_joint_comparison.py --run-dir runs/shen --selection best
```

绘图可通过 `--selection median` 选取按联合 WRMS 排序居中的完整模型。不确定度取各组重启最优模型的逐深度样本标准差。Shen 的频散预测由发布的 $V_S$ 剖面经弹性正演得到。

重复调用 `invert()` 并更换 `seed` 可在同一求解器上运行独立的 PSO，沿用训练状态。调用 `invert(..., capture_final=True)` 可额外保留最后一代全部粒子的参数、预测曲线、有效位和 WRMS。

```bash
python -m unittest discover -s tests -v
```

测试会在临时目录编译 CPU 库，核对解析半空间、提示与无提示求根、相群速度联合 WRMS、PSO 可复现性及训练状态继承。见 [CPU 与 CUDA 验收记录](VALIDATION.md)和 [第三方源码与许可说明](THIRD_PARTY_NOTICES.md)。
