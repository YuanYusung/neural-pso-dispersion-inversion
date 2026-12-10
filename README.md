# Rayleigh 波频散正演与 PSO 反演

本仓库提供基阶 Rayleigh 波正演与 PSO 反演。默认使用相速度，CPU 还支持相速度和群速度联合反演。PSO 使用 13 维沉积层、结晶地壳和地幔样条参数，将模型离散为 301 行弹性结构。两层 64 单元网络用上一批物理根和当前模型变化预测求根区间。每个粒子仍进入 FP64 物理求根流程，保留有序括根、`1e-10` 精修参数和物理回退。网络预测和更新使用 FP32。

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

示例包含单调、低速层、软表层三种结构，参考频散由独立 Dunkin 正演生成。示例脚本加入固定种子的高斯噪声，并另生成用于连续正演的 8 批模型。首次运行从种子初始化网络，先用物理搜索收集反馈。Local Guide 平均每处理 16 个模型抽取 1 条反馈，每累计 4,096 个模型且有有效反馈时训练 4 步。未用完的计数和已收集的反馈可跨 PSO、格点及检查点续接。新建求解器运行 64 粒子、8 代的短例时会先积累反馈。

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

`--replay local` 为 Local Guide 混合当前格点反馈与跨格点回放。`--replay both` 同时训练 Global Guide。在每个格点的第一代，已校准的 Global Guide 从当前模型预测整条曲线的搜索中心和半宽，FP64 内核按现有流程求根与回退。随后由 Local Guide 使用格点内的物理根历史。

CPU 和 CUDA 驻留路径的 Local Guide 按模型变化量缩放局部预测，并在训练中使用反向配对样本及周期方向的斜率损失。CPU 还复用引导所需的特征与诊断缓冲区，符合并行条件的大批量推理会分给 4 个线程。

从空库启动时，首个格点的第一代用无提示物理搜索产生训练样本。Global Guide 在首条有训练标签的轨迹结束时进行冷启动训练，随后每累计 102,400 个模型且收到新标签时，在轨迹结束后更新。引导就绪后，每个新格点的首代留出一小部分粒子继续收集无提示标签，Global Guide 使用单独的样本校准搜索窗。检查点保存两条分支、训练预算及校准状态和相应回放池。省略 `--replay` 时从已有检查点恢复模式，无回放状态的旧检查点与新建求解器默认使用 `off`。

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
| `forward` | NPZ 中的 `periods[T]` 和 `theta[B,13]` 或 `theta[G,B,13]`。连续批次的同一行表示同一模型轨迹 |
| `invert` | NPZ 中等长的 `periods`、`observed`、`sigma`，分别为周期、观测相速度和测量标准差 |
| `route` | JSON 数组，每项包含格点 ID `site` 和 NPZ 路径 `input`，相对路径以清单所在目录为基准 |

周期以秒计，按严格升序提供。速度、厚度与密度分别用 km/s、km 与 g/cm³。模型上部是 300 个各厚 0.5 km 的有限层，末行为半空间。归一化参数均在 `[0,1]` 内，顺序和先验边界见 `rayleigh_pso.models`。反演会跳过非有限观测及无正测量误差的周期。任一有效观测周期缺根时，该粒子的代价为无穷。有效位采用有序基阶物理根和亚半空间速度筛选。

CPU 正演的 NPZ 可另带 `group_periods`，这些周期须包含在 `periods` 中。输出增加 `u` 和 `group_valid`。单格点 CPU 反演可用 `invert --group-input group.npz` 加入群速度，文件同样包含 `periods`、`observed` 和 `sigma`。联合 WRMS 对相速度和群速度各观测点按各自标准差归一化后一起计算，轨迹另存 `best_u` 及两个分量的 WRMS。

安装 `disba==0.7.0` 并构建当前版本的 CPU 库后，可在联合反演中加 `--disba-phase`。相速度使用原版 disba 的输出，群速度内核在原相速度附近验证有符号括区并精修供求导使用的根。Python 可用 `rayleigh_pso.disba_forward.DisbaGroupForward` 批量调用。该模式的方程求值计数覆盖局部精修和群速度求导，原版 disba 相速度搜索另行计时。

频散排序保留清单首格。两点逐周期相速度差除以 `sqrt(sigma_a² + sigma_b²)` 后取均方根，再用最近邻和 2-opt 生成顺序。此模式要求各格的有效周期完全相同。`--order input` 按给定顺序访问，地理路线可直接写进清单。若该模式下各格周期不同，正演和校准使用周期并集，各格拟合使用自己的有效周期。两种顺序均按清单原序分配格点种子，格内更新，格间继承权重、优化器和校准。

- `forward.npz` 保存每批相速度 `c`、有效位 `valid`、方程求值次数 `n_eval`、回退与提示槽计数以及分项用时。
- `trajectory.npz` 保存逐代 `best_theta`、`best_c`、`best_cost`、有效粒子数、方程求值与回退计数。用 `full_layers(best_theta[-1])` 可重建最优弹性模型。
- `summary.json` 记录模型数、检查点指纹及分项耗时。反演摘要还记录最优 WRMS 和控制随机流指纹。正演计时包含特征、窗口推断、设备传输和物理求根，分层与训练分别计时。
- `guide_after.pt` 保存离站状态。检查点的周期须与求解器周期网格一致。`route.json` 记录实际访问顺序、各格种子和已完成格点。每个结果使用新目录，完整输出以 `summary.json` 为标志。

## Python API 与测试

```python
from rayleigh_pso.forward import GuidedForward
from rayleigh_pso.inversion import Observation, invert

obs = Observation.load("runs/example-inputs/lvz.npz")
solver = GuidedForward(obs.periods, workers=8, seed=2025)
result = invert(solver, obs, particles=64, iterations=8, seed=2025)
print(result.summary["best_wrms"])
```

`GuidedForward.solve(theta)` 正演一个模型批次并收集在线反馈。`finish()` 完成已达到预算的 Global Guide 更新并保留 Local Guide 的反馈余量，`reset_history()` 为下一条独立轨迹清空粒子历史。`invert_route()` 管理跨格顺序与检查点，`solve_physical()` 可用同一原生内核做无提示物理复算。

重复调用 `invert()` 并更换 `seed` 可在同一求解器上运行独立的 PSO，沿用训练状态。调用 `invert(..., capture_final=True)` 可额外保留最后一代全部粒子的参数、预测曲线、有效位和 WRMS。

```bash
python -m unittest discover -s tests -v
```

测试会在临时目录编译 CPU 库，核对解析半空间、提示与无提示求根、相群速度联合 WRMS、PSO 可复现性及训练状态继承。见 [CPU 与 CUDA 验收记录](VALIDATION.md)和 [第三方源码与许可说明](THIRD_PARTY_NOTICES.md)。
