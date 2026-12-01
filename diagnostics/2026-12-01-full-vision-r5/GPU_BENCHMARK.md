# GPU_BENCHMARK

## 硬件与后端

| 项 | 结果 |
|---|---|
| GPU | Intel(R) Arc(TM) Graphics（集显），无 NVIDIA |
| `nvidia-smi` | 不存在 |
| CUDA | 不可用 |
| PyTorch | 未安装；本轮尝试装 CPU 轮子超时，未完成 |
| CAOS 后端 | NumPy CPU（E2 reference）；`HybridTorch` 需 torch(CUDA)；WebGPU 为浏览器 TypeScript/WGSL，未在本机跑 |
| 一致性测试 | GPU 未运行，无法谈一致性 | 

## CPU 实测（官方完整视叶）

| 指标 | 值 |
|---|---:|
| 单个 graded 5 ms 步 | **81.7 ms** |
| 帧→1,771 柱桥接 | 4.3 ms |
| 一个 100 ms tic（20 步） | **1.66 s** |
| tic/s | **0.60** |
| 全脑 E2 一个 100 ms tic | **18.6 s** |
| 10 万 tic 训练粗估 | ~46 h（视叶读出）；全脑不可行 |

## 与 R4 对比

- R4 闭环约 2 s/tic（视叶）；R5 1.66 s/tic，**约 1.2×**，主要来自少一次多余状态拷贝与列读出替代全单元集合运算，不是算法级加速。
- 全脑未变（18.6 s/tic）。

## 结论

- GPU 加速 **BLOCKED**：硬件无 CUDA；PyTorch 安装超时；WebGPU 引擎仅浏览器。没有为了“看起来快”删神经元或改方程。
- 训练成本：视叶读出可做短程（几小时 10 万 tic）；全脑闭环/训练在本机不可行，除非 GPU 或 WebGPU 可用。
- 下一步可试：torch XPU（Intel Arc）或 CAOS npm WebGPU 引擎，先过官方 parity 再用。

## 状态

**PASS（CPU 测量）/ BLOCKED（GPU）**。
