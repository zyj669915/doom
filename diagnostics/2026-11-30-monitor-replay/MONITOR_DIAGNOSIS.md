# Windows 资源监视器故障诊断

## 历史停机

**VERIFIED**。上轮资源门禁已放行。监视线程记录发布错误 WinError 5，主线程在 `column_replay.py:384` 的 `check()` 收到停止信号，退出现场保存在上轮 `replay.log`。旧实现通过同目录随机名 `mkstemp`、`fdopen`、flush、fsync、离开 with 后调用 `os.replace`，替换固定目标。报错中的实际源路径为 `D:\doom\diagnostics\2026-11-30-column-replay\.replay_resource_trace.json.1mfskf49.tmp`，目标为 `D:\doom\diagnostics\2026-11-30-column-replay\replay_resource_trace.json`。

历史报告记得采样错误 0、8 次样本、最低可用 RAM 8,426,221,568 B、commit 9,699,803,136 B，采样进程树峰值 RSS 379,080,704 B、private commit 356,687,872 B。退出后的最后一次记录明确标记资源读取 OK，时间为北京时间 18:54:05.166525，可用 RAM 8,443,174,912 B、commit 9,699,803,136 B。旧代码覆盖同名报告并仅保留字符串化的写入错误。**UNVERIFIED**。历史替换前最后一次成功发布的单独样本、实际句柄的持有进程和原始 OSError traceback 未保留。可以从历史日志复原主线程停止 traceback 和 OS 错误码，不能把退出样本当作故障前样本。

## 复现与证据

**VERIFIED**。在同一块 Windows 文件系统的隔离样本中，CreateFileW 为固定目标持有读取句柄时，原 `os.replace` 触发 `PermissionError`、WinError **5**、errno **13**。测试分别给目标读句柄共享标志 1、3、7，其中 7 含 DELETE 共享，本机三个夹具均观察到同一异常。每个复现都在关闭源临时写入句柄后调用替换，且旧目标内容不变。无目标持有句柄的独立对照确实完成替换。测试 JSON 保存每个异常的完整 traceback、实际路径、共享标志及关闭状态。

**SUPPORTED**。目标占用是可复现、与历史征象兼容的直接机制。历史当时是否恰有监视轮询读者、具体哪个进程、ACL 或端点安全软件是否参与，均 **UNVERIFIED**。本轮首个测试夹具假定共享标志 7 下替换一定成功，该假定在本机失败。保留了初测工件，复测加入无句柄对照，未更改监视器判定。

## 修复及测试

诊断副本继续调用旧版 Windows 资源采样、同一 CPU 进程树采样、同一准入门槛、同一运行期 RAM/commit 余量。报告写入独占目录，每个采样写唯一临时文件，flush/fsync 并关闭后同卷原子重命名到从未发布过的序号。读者持有以前的报告句柄时，后续发布使用不同的目标。采样与文件 I/O 发生在读报告的锁外。任何真实发布失败、采样损坏、线程异常退出或发布心跳超时均锁存停止信号。故障保留已提交快照和原始科学文件。不能发布时，stderr 保留完整故障记录，失败的临时工件保留供审计。

**VERIFIED**。7 个测试全部通过，覆盖本机正常真实采样与持续占用旧快照、实际新目标文件冲突、可用 RAM 低于 3 GiB、可用 commit 低于 512 MiB、模拟资源 API 失败、监视线程 SystemExit。新目标冲突的实测 WinError 为 183。故障前最后成功的快照是序号 1，故障发生于尝试 2。测试核验原始 CSV、首份资源样本哈希及临时文件仍在。用模拟资源施加超限，仅发生在轻量夹具中，正式运行采用原 Windows 实际采样。一次性正式启动写入独占准入记录。

[监视器测试与受控异常堆栈](monitor_tests.json) · [首测记录](monitor_tests_attempt1.json) · [隔离副本补丁](monitor.patch) · [历史退出日志](../2026-11-30-column-replay/replay.log) · [历史资源报告](../2026-11-30-column-replay/replay_resource_trace.json)

