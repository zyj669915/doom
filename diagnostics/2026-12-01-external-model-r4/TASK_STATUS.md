# TASK_STATUS（R4，2026-12-01）

| 任务 | 状态 | 证据 |
|---|---|---|
| 03 资源检查 | PASS | `environment.txt`；D 569.7 GB、RAM 32 GB、无 CUDA |
| 04 下载 CAOS_FlyCNS | PASS | commit a9814a；代理修复；`git_commit.txt` |
| 05 源码阅读/代码地图 | PASS | `CAOS_CODE_MAP.md` |
| 06 独立环境 | PASS | `CAOS_FlyCNS\.venv`；`pip_freeze.txt`；`pip check` 无冲突 |
| 07 官方小测试 | UNVERIFIED | 4 passed / 2 skipped（torch、flyvis 提取缺失）；parity 2 skipped |
| 08 动力学对比 | PASS | `DYNAMICS_COMPARISON.md` |
| 09 数据复用审计 | PASS（lite） | 25,582,938 边、124,177,617 突触、1,771 列与官方计数一致；syn-points 缺失已声明 |
| 10A Flyvis 原网络复现 | UNVERIFIED / NOT_RUN | 缺 `responses-000`、`lattice-000`；未下载 flyvis 训练数据 |
| 10B MaleCNS 真实视叶 | PASS（构建+灰态+光响应） | 101,219 单元、9.05 M 连接；灰态 0 偏差；闪光 16,697 活跃单元 |
| 10B T4/T5 方向选择性 | NOT_RUN | 需官方眼几何/移动边缘协议 |
| 11 视觉→运动传播 | PASS | E2：VP 4,097 / 下行 1,933 / 运动 1,581（300 ms） |
| 11 分层潜伏期 | NOT_RUN | 未保存逐 5 ms 分层序列 |
| 12 Doom 适配器 | PASS（部分） | `visual_bridge.py`、`caos_backend.py`、`doom_caos_loop.py`；状态跨 tic 保留 |
| 13 新旧后端切换 | NOT_RUN | 旧后端保留未改；统一 CLI 未实现 |
| 14 目标位置识别 | FAIL | 离线 ±112：VP 44/45，全右侧；无可分左右信号 |
| 15 Level 1 静态对准 | FAIL | 神经 0/2；质心对照 0/2（8.3°）；理想控制器 2/2 |
| 15 Level 2–5 | NOT_RUN | 依赖 Level 1 |
| 16 FlyGM 研究 | PARTIAL | 论文/项目页核验；无官方代码；仅架构设计 |
| 17 可训练图版本 | NOT_RUN / BLOCKED | 仅设计；未训练 |
| 18 训练体系 | NOT_RUN | 无可靠读出 |
| 20 交付文件 | PASS | 本目录 |
| 可玩版本/GIF | NOT_RUN | 无通过验证的控制器 |

## 关键数字

- 旧模型 VP：0.0035 Hz/细胞，79.7% 无输入。
- 新 E2：10 s 计算换 300 ms 生物时间；VP 4,097、下行 1,933、运动 1,581；灰态 0。
- Doom 闭环：神经 +24.33 / −12.51°，0/2。

## 资源与红线

- 未改官方连接组、冻结快照、生产默认参数；未改权重/递质符号。
- 未下载 13 GB 大表；未训练；内部更新 0。
- 计算总时长约 20 min（不含文档），未耗尽 120 min。
