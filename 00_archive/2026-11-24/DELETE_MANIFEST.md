# 删除清单（2026-11-24）

## 已归档后删除

| 路径 | 内容 | 去向 |
|---|---|---|
| `D:\doom\code\*`（除 `live\`） | 旧管线：`flyrl`(14)、`flyrl_next`(10)、`flyrl_stage`(5)、`tests`(14)、70 个根目录脚本（teacher_ppo / distill_fly / corridor_* / calibrate_scan1-8 / ablation_brain / readout_experiment / input_diagnosis …） | `legacy_code_configs_docs.zip` |
| `D:\doom\configs_stage`、`configs_next` | 三臂 stage 与 next 配置（29 项） | 同上 |
| `D:\doom\docs\*` | 旧文档 16 项 | 同上 |
| `D:\doom\models\*` | `distill-data.npz`、`student.pt`、`teacher.pt`（1.03 MB） | 同上 |
| `D:\doom\media\*` | 旧演示素材 12.09 MB | 未归档，直接删 |
| `D:\doom\`{`results.tsv`,`PROJECT_INTRO.md`,`SETUP.md`,`TRAINING_PLAN.md`,`README.md`} | 旧进度文件 | 未归档，直接删（README 已重写） |
| `D:\doom\`{`AGENTS.md`,`program.md`,`.clinerules`} | 旧的三臂约束（flyrl_stage_cli、2.46 tic/s、12h 长训授权） | `legacy_root\` |
| `D:\experiment\runs_stage_20261026\*`、`D:\experiment\logs\*` | 旧 run 产物 | 直接删 |
| `D:\fly\doomfly\outputs\doom\*`（除 `malecns_v1`）、`outputs\doom-learning` | 上游 run 产物（含 `libneural.so`，本机无编译器无法重建） | 直接删 |

归档包：`legacy_code_configs_docs.zip`，1.5 MB，167 项（含目录）。

## 保留未删

`D:\fly\brain-snapshot`、`D:\fly\doomfly\doom`（引擎）、`D:\fly\doomfly\connectome_data`、
`D:\fly\doomfly\outputs\doom\malecns_v1\graph.npz`（238.57 MB，键完整）、`D:\doom\data-reference`、
`D:\doomfly`（上游克隆及其第三视角文档）、`D:\doom\.git`（git 不在 PATH，暂为惰性目录）。

## 注意

- 本机没有任何 C++ 编译器（g++ / cl / clang++ 全缺），`libneural.so` 已随 outputs 删除且**无法重建**，
  现在只能走 numba 版 `doom.engine.Brain`，这是 1.1 s/tic 的直接原因。
- `git` 不在 PATH，`.git` 无法用于提交或回退。
