# doom — 用雄性果蝇全脑连接组（MaleCNS v1.0）实时驱动 ViZDoom

> 本地结构、代码地图与当前事实以 `docs/01-实质进度.md` 为准；`docs/02-踩过的坑.md` 记录了本文档与代码不一致的地方（第 30、39 条）。

## 入口

```powershell
cd D:\doom\code
$env:PYTHONPATH='D:\doom\code'
D:\fly\doomfly\.venv-neural\Scripts\python.exe -B -m live.loop --ticks 900
```

窗口四栏：游戏画面 / 两眼视网膜采样 / 脑（真实胞体点云 + 放电率着色）/ 解码出的动作与按键。
默认 `--neural-ms 100`（约 2.5 fps）；`--neural-ms 285.7` 为上游时间标定（约 0.9 fps）。

其他入口（同样先设 PYTHONPATH）：

| 用途 | 命令 |
|---|---|
| 录 GIF + 四帧拼图 + 逐 tic CSV | `-m live.record --ticks 48 --size 620` |
| 单帧面板 | `-m live.preview` |
| 输入层自检 / 增益标定 / 通道验证 / 刺激表 | `-m live.verify_input` / `live.calibrate_gain` / `live.visual_control` / `live.stim_table` |

## 路径

| 路径 | 是什么 |
|---|---|
| `D:\doom` | 本仓库（代码、文档、归档） |
| `D:\fly\doomfly` | 实际运行的引擎与脑图（`doom` 包、`graph.npz`、`.venv-neural`） |
| `D:\doomfly` | 上游 nftechie/doomfly 克隆，只读参考 |
| `D:\experiment` | 运行产物（`code` 是指向 `D:\doom\code` 的 junction） |

## 现在到哪一步

输入层已修（栅格 + 上游视口 + 增益标定，自检 4/4 通过）；转向通道成立；实时面板可看；
**forward 通道仍无可靠信号**；内部权重学习（多巴胺/Hebbian/e-prop）尚未开始，也不该现在开始。

详见 `docs/STATUS.md`（状态与待办）和 `docs/LIVE_LOOP.md`（链路、参数、实测数字）。
