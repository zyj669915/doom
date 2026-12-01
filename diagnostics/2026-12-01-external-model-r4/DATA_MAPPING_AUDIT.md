# DATA_MAPPING_AUDIT

## 现有资产

| 文件 | 内容 | 用途 |
|---|---|---|
| `outputs/doom/malecns_v1/graph.npz` | `ptr`(166,701)、`post`(25,582,938)、`weight`(signed×0.275)、`ids`、`retina`(3,335)、`uv/hexes`、`lamina`(7,114)、`superclass` | 边表与身份 |
| `connectome_data/malecns_v1/annotations.feather` | 211,577 行；`bodyId`、`type`、`assignedOlHex1/2`、`somaSide`、`rootSide`、`somaLocation`、`superclass` | 类型、侧、列、位置 |
| `normalized/neurons.feather` | 166,700 retained；`cell_type`、`neurotransmitter`、`superclass` | 类型回退、递质 |
| `neurotransmitters.feather` | body → 递质 | 符号 |
| 官方 13 GB syn-points | **缺失** | 突触质心、柱几何、完整 stand-in |

## 实际构建的数组（`build_lite_graph.py`）

| 数组 | 实测 | 与官方对照 |
|---|---|---|
| neurons | 166,700 | 一致 |
| edges | 25,582,938 | 一致 |
| synapses | **124,177,617** | 官方 124,177,617，一致 |
| columns | **1,771（左 879 / 右 892）** | 官方 879/892，一致 |
| neurons_with_column | 23,720 | 官方未给单值；23,720 为有 hex 的细胞 |
| neurons_with_soma | 139,662 | 官方 139,662，一致 |
| sign exc/inh/none | 104,261 / 59,262 / 3,177 | 官方 histamine 7,905；我们的 inh 含 GABA 22,069 + 谷氨酸 29,302 + 组胺 7,891 + 其他 |
| types | 11,752 | 官方 11,710 类型（差异来自 2,194 个注释缺失回退到 cell_type） |

**权重尺度**：旧 `weight` 是 `sign × count × 0.275`；`abs(weight)/0.275` 与整数计数在 <0.6 内一致，最大值 2,591，未饱和。

## 关键映射决定

- **bodyId**：`graph.ids` 已排序；所有注释按 `bodyId` reindex，未假定数组顺序相同。
- **侧**：`somaSide` L/R/M → 1/2/3，其次 `rootSide`，否则 0。
- **列**：`(side, hex1, hex2)` 唯一化，得到 1,771 列；与官方列数一致。
- **感光细胞**：3335 个 `R1-R6` 无 hex；按其突触目标所在列做加权众数分配（官方 `assign_photoreceptors` 的同样思路），5,047 个进入可照明列。
- **符号**：乙酰胆碱/多巴胺/章鱼胺/血清素 +1；GABA/谷氨酸/组胺 −1；unclear 0（与 `sign_of` 规则一致）。

## 缺失与影响

1. **syn-points 13 GB 缺失** → 无法计算 `measure_geometry`（头部地标、柱中心），因此 **未运行 CAOS 官方 eye 模型**；Doom 视觉桥使用工程近似（`visual_bridge.py`），已明确标注。
2. 无突触质心 → 无 position_source=centroid 的 25,941 个位置；仅 139,662 个 soma 位置。
3. 无突触级坐标 → stand-in 仅能按列缺失生成 1,712 个 R1-R6 补位，不能完全复刻官方 10,768 个照明单元。
4. 2,194 个神经元 `annotations.type` 缺失，回退 `cell_type`；类型表 11,752 而非 11,710。

**这些缺口不改变边、计数、列数和符号统计**；改变的是眼几何与 photoreceptor 补位完整性。不得把本文构建的图称为“官方编译版”。
