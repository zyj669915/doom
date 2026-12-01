# 方法来源与可访问性

- 把源码验证、任务内诊断和生理验证分开，给每次实验留下适用条件与数值容限。CURE 的 DOI 最初被站点重定向拦截，搜索可读到出版者索引与作者 PDF。2018 文章的全文入口可访问。 [CURE 出版者 PDF](https://www.nature.com/articles/s41540-026-00651-0.pdf) · [神经模拟 V&V 与可复现性框架](https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2018.00018/full)
- 从历史项目 oracle 取方程、tick 顺序与精度，再用本机 Brian2 2.5.1 实测。当前在线文档版本与本机版本不同，`unless refractory` 的只读语义可核对。 [Brian2 2.5.1 不应期文档](https://brian2.readthedocs.io/en/2.5.1/user/refractoriness.html)
- Shiu 与 Lappalainen 的 Nature DOI 首次直接访问受限，使用本机两份正式论文 PDF，Shiu 另有 Oxford 作者存档。本轮方法核对 Shiu 的阈值/不应期与 FlyVis 的递归网络及训练正则。参数来源不等同于当前 MaleCNS 视觉生理校准。 [Shiu 等 Oxford 存档](https://ora.ox.ac.uk/objects/uuid%3A9422e222-dc23-4182-b183-19b92505a7db/files/rs1784n08p) · [Lappalainen 等](https://doi.org/10.1038/s41586-024-07939-3) · [FlyVis 文档](https://turagalab.github.io/flyvis/)
- Berg 的 Cell DOI 直接入口受限，通过 Cambridge 存档验证跨数据匹配方法。原始官方 feather schema、预测字段与匹配计数由本机文件读取。 [Berg 等 Cambridge 存档](https://api.repository.cam.ac.uk/server/api/core/bitstreams/014024cf-3435-4a89-a5ed-bc34e2385772/content) · [Janelia 下载说明](https://male-cns.janelia.org/download/)
- Pugliese 的出版者跳转受限，PMC 正文与作者代码可访问。Váša/Mišić 可经出版者索引定位。本轮仅用于机制与空模型设计，没有运行外部工程。 [Pugliese 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC13142387/) · [Pugliese 作者代码](https://github.com/smpuglie/Pugliese_2026) · [网络零模型](https://www.nature.com/articles/s41583-022-00601-9)
