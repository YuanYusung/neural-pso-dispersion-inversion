# 第三方与实验来源

- `native_src/common` 的四个头文件取自 Modisp 0.6.0.dev5 的固定源码快照，适用 [BSD 3-Clause](LICENSES/Modisp-BSD-3-Clause.txt)。
- `native_src/packed_group.hpp` 的隐式微分和 Richardson 误差估计沿用 Modisp 0.5.0 的群速度算法，适用 [BSD 3-Clause](LICENSES/Modisp-BSD-3-Clause.txt)。
- `guided_tiled.cu`、`disba_scan_packed.cuh`、`profile_eval.cuh` 和 `packed_cpu_series.hpp` 取自 `rayleigh-online` 中已验证的 packed 求解器。前三个源文件取自 `jiangxi_pso_cpu_efficiency/tested_source.zip`，`guided_tiled.cu` 的 SHA-256 为 `770533f804ec94f05bf903478a7a405f39009a840cc0ac684d2819b3af360476`。有序基阶搜索沿用 disba 的 Dunkin 搜根思路，相关 [BSD 3-Clause 许可](LICENSES/disba-BSD-3-Clause.txt) 随附。
- 301 行模型与 `dong` 先验使用 Dong 等人的 13 参数表示及作者模板边界。作者代码及模板适用 [MIT 许可](LICENSES/Dong-MIT.txt)。
- `examples/reference_curves.npz` 收录既有合成试验的 3 条无噪频散及对应真值参数。相速度由独立的 disba Dunkin 求解生成。示例脚本使用固定合成标准差 0.03 km/s 和固定随机种子。
