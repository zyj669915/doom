# DATA_DOWNLOAD_REPORT

## 官方表（all four locked by CAOS v0.7.0）

| 表 | 字节 | SHA-256 | 校验 |
|---|---:|---|---|
| body-annotations | 14,483,314 | 2177e246…a9a3b2 | OK |
| body-neurotransmitters | 43,282,834 | 95c92892…879621 | OK |
| connectome-weights | 1,051,241,946 | e35da783…6afc1 | OK |
| syn-points | 13,061,489,098 | c16b1b63…f8f284 | OK |

下载日期：2026-12-01；来源：`https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`。
存放：`D:\doom\diagnostics\2026-12-01-full-vision-r5\raw\`（只读原始数据，不移动、不改名）。

## 过程

- 先 HEAD 核对 `Content-Length=13,061,489,098`，与 CAOS 锁定值一致；三个小表顺序下载。
- syn-points 单连接约 3–4 MB/s，下载到 4.24 GB 后改为 8 段 Range 并行（每段 ~1.10 GB），峰值合计约 29 MB/s。
- 第 2 段一度停滞在 129 MB；重启时误起两个写同一文件的 curl，已终止冲突进程、删除半文件并按原区间完整重下，最终长度精确。
- 拼接后逐字节校验：**size 13,061,489,098，SHA-256 c16b1b63…f8f284 与锁定值完全一致**。
- 未绕过哈希校验，未修改 `release/malecns_v1.py` 的任何常量。

## 磁盘

- 下载前 D 盘可用 611 GB，四表合计 14.1 GB；下载后仍 >590 GB。
- 无重复完整副本：分段临时文件在拼接校验后删除。

## 结论

**PASS**：四份官方表齐备且哈希全部匹配，可以进入官方编译。
