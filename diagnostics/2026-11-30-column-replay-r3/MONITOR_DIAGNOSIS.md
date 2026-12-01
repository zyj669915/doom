# 资源监视器故障诊断与隔离修复

**结论**：上一轮中断不是资源耗尽、不是权限配置错误，而是 Windows 对 `os.replace` 的单次拒绝（`WinError 5`）；机制已在本机用可复现的句柄争用测试确认，修复后 7/7 测试通过，门禁阈值与 900 s 预算一字未改，科学实验在修复后完整跑完一轮。证据等级：机制 **VERIFIED**，具体占用进程 **HYPOTHESIS**。

## 1. 原始故障证据（来自封存记录，未改动）

```
Traceback (most recent call last):
  File "...\guard.py", line 62, in main
    ans = module.run(out, check)
  File "...\column_replay.py", line 384, in run
    check()
  File "...\guard.py", line 50, in check
    raise RuntimeError("resource monitor requested stop")
RuntimeError: resource monitor requested stop
```

```
write_errors: 资源报告原子写入失败：[WinError 5] 拒绝访问。:
'.replay_resource_trace.json.1mfskf49.tmp' -> 'replay_resource_trace.json'
sample_errors: []           # 采样本身全部成功
sample_count: 8
min_ram_available_bytes: 8426221568      # 7.85 GiB
min_commit_available_bytes: 9699803136   # 9.03 GiB
```

- 异常类型：`PermissionError`（`OSError`，`winerror=5`，`ERROR_ACCESS_DENIED`）。
- 位置：`legacy_resources.py:424` 的 `os.replace(temporary, self.path)`。
- 源文件：`.replay_resource_trace.json.<随机>.tmp`，目标文件：`replay_resource_trace.json`，同目录（`D:\doom\diagnostics\2026-11-30-column-replay`）。
- 最后一次成功采样：同一轮的其余 7 次写入都成功，最终 `__exit__` 写入也成功（现存文件 mtime 18:54:05 且含该错误），可证 **失败是单次、瞬时的**。
- 触发时机：`check()` 在 `positive_fixture` 之后通过、在 `warm_black_frames` 首次 `check()` 处失败，即失败发生在 `plan_edges` / `shuffle_offsets` 期间的那次 2 s 采样。
- 资源状态：RAM 7.85 GiB 剩余、commit 9.03 GiB 剩余，远高于 3 GiB / 512 MiB 余量 —— **不是资源门禁触发**。

## 2. 排除项（均为本机实测，非推断）

|候选原因|检查结果|判定|
|---|---|---|
|静态 ACL / 权限|目录 `Authenticated Users: Modify, Synchronize`（继承）；同轮 8 次写入 7 次成功|排除（**VERIFIED**）|
|只读属性 / 重解析点|目标文件 `Archive`；`D:\doom`、`diagnostics`、运行目录均无 `ReparsePoint`|排除（**VERIFIED**）|
|Defender 受控文件夹访问|`EnableControlledFolderAccess = 0`|排除（**VERIFIED**）|
|第三方安全软件 / 云同步|`SecurityCenter2` 仅 Windows Defender；`BaiduNetdiskUtility` 已停止；OneDrive 未同步 `D:\doom`|排除（**VERIFIED**）|
|磁盘或文件系统故障|`D:` NTFS、Healthy；System 日志该时段无相关事件|排除（**VERIFIED**）|
|资源不足|见 §1|排除（**VERIFIED**）|

## 3. 机制确认（VERIFIED）

用 `CreateFileW` 以 `GENERIC_READ + FILE_SHARE_READ`（不含 `FILE_SHARE_DELETE`）短暂打开目标 JSON，在隔离沙箱中复现出**与封存记录逐字符同型**的报错：

```
PermissionError: [WinError 5] 拒绝访问。: '...\.trace.json.<rand>.tmp' -> '...\trace.json'
```

这解释了为什么错误码是 5 而不是 32：Windows 在 `MoveFileEx(REPLACE_EXISTING)` 的目标文件存在未允许删除共享的句柄时，返回的是 `ERROR_ACCESS_DENIED`。释放句柄后同一进程的下一次重试立即成功，且并发读者全程没有读到半截 JSON（`reader_errors = []`）。

**具体是哪个进程在 18:53:5x 持有该句柄，事后无法证实**：无 Sysmon、Defender 操作日志该时段为空、`fltmc` 需管理员权限（当前 `0x80070005`）。候选为实时防护扫描、Windows Search 索引或并行 agent 对该目录 JSON 的读取 —— 保持 **HYPOTHESIS**，不写进结论。

## 4. 修复方案（`monitor.patch`，只作用于隔离副本）

|改动|意图|fail-closed 是否保持|
|---|---|---|
|仅对 `winerror ∈ {5,32,33}` 做有限重试，退避 `0.05/0.1/0.2/0.4 s`，总等待 `≤ min(0.6×采样间隔, 1.5 s)`|吃掉瞬时争用，不阻塞采样节拍|是：重试耗尽仍停止|
|每次尝试新建唯一临时文件、显式 `close()`、失败即 `unlink`|不残留 tmp、不漏句柄|是|
|`write_retry_events`（重试后恢复）与 `write_errors`（重试耗尽）语义分离|瞬时抖动 ≠ 致命失败|是：只有后者触发停止|
|重试耗尽后另写一份 `*.fatal-<UTC>.json`（`x` 模式，绝不覆盖正式报告）|即使正式报告持续被占，也留下故障证据|是|
|`stop_codes`：`SAMPLE_UNKNOWN` / `RESERVE_RAM` / `RESERVE_COMMIT` / `REPORT_WRITE` / `MONITOR_THREAD`|停止信号带可判别原因|是|
|采样线程整体 `try/except` + `thread_alive` 属性 + `guard.check()` 线程存活检查|线程静默死亡等于监视器失能，必须停机|是（新增更严的一路）|

未改动：`SYSTEM_RESERVE_BYTES = 3 GiB`、`ACTIVE_COMMIT_RESERVE_BYTES = 512 MiB`、`resource_budgets.replay = [1.5, 2.0, 900]`、`gate()` 判定逻辑、任何绕过或降级路径。

## 5. 轻量测试（`monitor_tests.json`，7/7 PASS，合计约 5 s）

|用例|目的|关键证据|
|---|---|---|
|`normal_write`|正常采样与原子发布|4 次采样 4 次发布成功，无 tmp 残留，`active` 正确收尾|
|`transient_lock_recovered`|短暂占用|第 4 次尝试恢复，等待 0.35 s，`stop_requested=false`，读者零错误|
|`persistent_lock_fail_closed`|持续占用|5 次尝试后停，`stop_codes=[REPORT_WRITE]`，旧报告未被破坏，`fatal` 记录生成，无 tmp 残留|
|`reserve_threshold_stop`|低于安全余量|`[RESERVE_RAM, RESERVE_COMMIT]`，阈值测试后已还原|
|`sample_failure_stop`|采样函数异常|`[SAMPLE_UNKNOWN]`，未知按未知处理，不当成零用量|
|`monitor_thread_death`|采样线程崩溃|`thread_alive=false`，`[MONITOR_THREAD]`，报告落盘|
|`crash_preserves_records`|进程被强杀|子进程 `returncode=7`，报告保留（无 `finished_at_utc`），`raw.bin` 保留，无 tmp|

## 6. 正式运行中的监视器表现（VERIFIED）

```
started=2026-11-30T20:59:32Z finished=2026-11-30T21:00:29Z
samples=26  write_attempts=26  recovered_retries=0  write_failures=0  stop=False codes=[]
min_ram=9254735872  min_commit=9193377792  peak_tree_rss=589811712
```

57 s 实际墙钟、26 次采样零重试零失败。**本轮不再出现任何替换拒绝**，但这是一次单点运行，不能证明今后不再发生；重试逻辑的存在正是为此。

## 7. 遗留与边界

- 未能证实的：封存故障中具体占用进程（缺 Sysmon / handle 快照 / 管理员权限）。
- 未做的：`fltmc` 过滤驱动清单、Defender 排除项（均需管理员）。
- 第 5 节测试用的是 `FILE_SHARE_READ` 句柄压测，不能代表所有 Windows 拒绝替换的成因（例如卷级配额、EFS 拦截）。
- 补丁只在 `D:\doom\diagnostics\2026-11-30-column-replay-r3` 生效，**未合并到生产代码**。

## 8. 为什么上一轮"15 分钟预算"不能直接续跑

`guard.py` 的 replay 预算按"首尝试起始时间"扣减（上一轮已打印 `remaining 775 s`）。本次是全新目录、全新尝试，`replay_attempt1` 不存在，因此预算从本次 `monotonic` 起点计 900 s；900 s 上限本身未改。旧目录内的历史扣减记录原样保留，未被触碰。
