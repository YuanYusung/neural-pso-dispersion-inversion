# Rayleigh 波频散正演与 PSO 反演

本仓库面向基阶 Rayleigh 波相速度。PSO 使用 13 维沉积层、结晶地壳和地幔样条参数，将模型离散为 301 行弹性结构。两层 64 单元网络用上一批物理根和当前模型变化预测求根区间。CPU 和 CUDA 共用 FP64 有序括根、精修与物理回退，网络预测和更新使用 FP32。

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

示例包含单调、低速层、软表层三种结构，参考频散由独立 Dunkin 正演生成。示例脚本加入固定种子的高斯噪声，并另生成用于连续正演的 8 批模型。首次运行从种子初始化网络，先用物理搜索收集反馈。首次更新后启用网络提示，每批最多抽取 64 个反馈模型，每 4 批训练 4 步，批序列结束时处理剩余反馈。

可把已有频散网格匹配的 PSO 检查点作为初始状态。以下命令从单格示例保存的权重、Adam 状态和区间校准开始，重新初始化粒子与随机流。

```bash
rayleigh-pso invert --input runs/example-inputs/lvz.npz \
  --checkpoint runs/lvz/guide_after.pt --seed 2026 \
  --particles 64 --iterations 8 --output runs/lvz-warm
```

## CUDA

准备能识别设备的 CUDA 版 PyTorch 和包含 NVCC 的 CUDA Toolkit。A800 对应 `sm_80`，RTX 5050 对应 `sm_120`。RTX 5050 使用支持 `sm_120` 的 CUDA Toolkit 12.8 或更新版本。通过 `CUDA_VISIBLE_DEVICES` 指定设备。

```bash
# 在相应设备和工具链上选择构建目标，也可以在同一目录存放两种库
rayleigh-pso build --backend cuda --arch 80
rayleigh-pso build --backend cuda --arch 120
rayleigh-pso invert --backend cuda --input runs/example-inputs/lvz.npz \
  --particles 64 --iterations 8 --output runs/lvz-cuda
```

构建与运行默认使用当前目录的 `build/native`。在其他目录工作时，给相关命令传入同一个 `--native-dir`。可用 `--cxx` 和 `--nvcc` 指定编译器，用 `--cuda-threads` 设置每块线程数，默认 16。

## 首代引导与跨格点回放

`--replay local` 为 Local Guide 混合当前格点反馈与跨格点回放。`--replay both` 同时训练 Global Guide。在每个格点的第一代，已校准的 Global Guide 从当前模型预测整条曲线的搜索中心和半宽，FP64 内核按现有流程求根与回退。随后由 Local Guide 使用格点内的物理根历史。

从空库启动时，首个格点的第一代用无提示物理搜索产生训练样本。引导就绪后，在线运行在每个新格点的首代留出一小部分粒子继续收集无提示标签，Global Guide 使用单独的样本校准搜索窗。检查点保存两条分支、训练及校准状态和相应回放池。省略 `--replay` 时从已有检查点恢复模式，旧检查点与新建求解器默认使用 `off`。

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

`GuidedForward.solve(theta)` 正演一个模型批次并收集在线反馈。`finish()` 处理尾批反馈，`reset_history()` 为下一条独立轨迹清空批次历史。`invert_route()` 管理跨格顺序与检查点，`solve_physical()` 可用同一原生内核做无提示物理复算。

```bash
python -m unittest discover -s tests -v
```

测试会在临时目录编译 CPU 库，核对解析半空间、提示与无提示求根、PSO 可复现性、检查点和跨格继承。见 [CPU 与 CUDA 验收记录](VALIDATION.md)和 [第三方源码与许可说明](THIRD_PARTY_NOTICES.md)。
