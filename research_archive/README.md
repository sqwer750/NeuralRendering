# 历史实验归档

此目录保存现存历史源码、配置、数据、报告、失败记录与构建，不属于当前 Python 包或 Unity 编译目录。旧启动入口不保证可直接运行。

- `original_layout/`：按原仓库相对层级保存移入的内容。
- `pre_refactor_sources/`：迁移开始时实际工作区的源码与配置快照，包含未提交改动。
- `migration/`：迁移前 SHA-256 清单、Git 状态、输入迁移记录与验证结果。
- [版本索引](experiment_index.json)：按历史阶段查找源码与文档；V14 非最终候选也属于封存内容。
- [路径映射](path_map.json)：从旧路径追踪已迁移内容（迁移时回执；个别目标已按用户指示删除，见[授权删除记录](migration/authorized_deletions/)）。
- [逐文件清单](inventory.jsonl)：原文件大小、SHA-256 和保留位置。
- [完整性验证](migration/retention_verification.json)：对照迁移前实际工作区，而非仅对照 Git HEAD。
- [授权删除记录](migration/authorized_deletions/)：2026-11-25 / 2026-11-26 按用户指示删除的归档载荷、影响说明与当前保留量。
- [函数提取记录](migration/tools/extraction_map.json)：原函数与当前命名之间的溯源线索；当前执行关系以主线架构文档为准。

V3 正式数据、模型和当前必需的输入归主线所有。版本号命名的旧目录中若存在 V14 正式输入，该输入按用途迁入主线；历史回执保留原字节，并由迁移映射说明去向。

此前已删除的早期查询池、浮点采集和缓存不会因归档恢复。PNG、哈希和报告不等于原始浮点数据。新的补采与训练不会覆盖历史失败记录。

迁移时逐文件校验了 95,946 个代码、数据和记录文件（34,510,599,485 字节）。2026-11-26 按用户指示删除 C 档旧构建后，当前保留 94,798 个文件（30,743,410,893 字节）；缺失的 1,148 个文件全部位于已删除的 `original_layout/output/v14_pcss_comparison_20261010/` 与 `v14_performance_20261010/`，清单、哈希与影响说明见[授权删除记录](migration/authorized_deletions/)。另有 19 个 Unity 可重新生成的 IDE 工程文件单列排除，24 个本轮新建的迁移工具文件不计入原始载荷。`pre_refactor_sources/` 保存当时未提交的源码与配置改动。

`migration/failed_captures/` 另存本轮补采调试中无效的数据证据、设置、逐文件哈希和清理回执；只清理了本轮新生成的无效数值缓存，保留了元数据和代表帧，未删除迁移前的载荷。旧初始化参考权重仅在 `migration/numerical_reference/`，不属于当前模型输入。
