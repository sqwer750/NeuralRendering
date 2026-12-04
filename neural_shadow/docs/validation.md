# 当前验证与已知边界

重组验收和模型质量验收分别记录。

已保存的初始提取验证位于 `research_archive/migration/extraction_parity.json`：五个固定序列帧、V3 输出、真实 512 查询上的损失、全部参数梯度及训练归一化新旧逐位一致。当前测试使用独立保存的参考输入与输出，不导入归档。

当前回归覆盖：选定模型身份、导入边界、固定序列 GPU 输出、导出权重声明、Adam/调度器与三个随机流的断点恢复。权重声明的验证排除注释文字差异；不会为匹配旧注释而改写用户已有 Shader 说明。

2026-11-17 的实际验证结果：

| 检查 | 结果与证据 |
|---|---|
| 历史载荷保留 | 迁移时 95,946 个迁移前文件、34,510,599,485 字节逐文件 SHA-256 校验通过；2026-11-26 按用户指示删除 C 档（1,148 个文件 / 3,767,188,592 字节）后现存 94,798 个文件 / 30,743,410,893 字节，其余条目实测无缺失；见 `research_archive/migration/retention_verification.json` 与 `research_archive/migration/authorized_deletions/` |
| 当前包独立性 | 不含历史目录和旧初始化权重的独立文件副本，使用构建的 wheel 通过身份、112 分片哈希、导入边界及 4 项 Python 回归；见 `artifacts/v14/archive_independence.json` |
| 初始训练配方回放 | 显式旧初始化参考 + 5600 更新，602 个参数与定版逐位相同；见 `artifacts/v14/reference_recipe_replay/comparison.json`。这是单独的数值回放证据 |
| 新补采 | 空间配对 1024 帧、连续运动 512 帧全部通过数值审计；教师最大 MSE 分别为 4.964453238480161e-6、4.316479073321069e-6，阈值 5e-6 |
| 从 V3 完整复现 | 新采集 → 1,441,792 条初始化查询 → 20 epoch 新初始化 → 5600 更新最终训练 → 四组评估 → 导出，全部完成；见 `artifacts/v14/from_v3_reproduction/receipt.json` |
| 初始化权重比较 | 新训练的 441 个参数与历史参考逐位相同，最大差 0；见该运行 `bootstrap_comparison.json`。训练本身没有读取归档中的旧初始化 |
| 最终权重比较 | 新训练的 602 个参数与选定 V14 逐位相同，最大差 0；见该运行 `checkpoint_comparison.json`。序列化封装哈希不同，原选定模型未替换 |
| 原始采集到最终查询 | 一组真实三帧重建的 1280 条查询、31 个字段与原保留分片逐位相同；见 `artifacts/v14/query_reconstruction_parity.json` |
| 历史指标一致性 | 可用的 12 个动态验证序列共 540 项冻结指标复核通过，最大绝对差 5.551115123125783e-17；见 `artifacts/v14/evaluation_metric_parity.json` |
| 当前 Unity 算子 | V14 4 项 + V3 8 项 GPU 检查通过；最终工程合计 12 项重新通过，见 `output/v14/current_gpu_tests.xml` |
| 原生计时能力 | 真实 D3D11 时间戳查询测试 1/1 通过；见 `output/v14/camera_timer_tests.xml`，不代表完整帧预算通过 |
| Unity 来源边界 | 检查 127 个已封存脚本 GUID，当前序列化资产没有引用它们；见 `artifacts/v14/unity_source_boundary.json` |
| 独立 Player | 新采集入口 16 帧审计通过；独立资产 3 帧数值、二值 mask、ground=1 编号和教师审计通过；见 `artifacts/v14/current_capture_smoke/`、`independent_capture_verified/` |
| 当前发布包 | 从唯一 UPM 源码打包，57 个文件的内容哈希与源目录一致；见 `releases/v14_current/verification.json` |

历史载荷范围在 2026-11-26 有变更：按用户指示删除 C 档归档构建后，清单由 95,946 个文件 / 34,510,599,485 字节变为 94,798 个文件 / 30,743,410,893 字节。缺失的 1,148 个文件全部位于 `original_layout/output/v14_pcss_comparison_20261010` 与 `v14_performance_20261010`（旧 Unity Player 构建）；2026-11-26 实测其余 inventory 条目全部存在。原始 `sha256`、逐文件清单与影响说明见 `research_archive/migration/authorized_deletions/`。

从 V3 重训的运行还评估了复合动态 192 帧、扩展动态 384 帧、历史静态回归 12 帧、实际静态序列 64 帧。前两组与选定模型的参数一致，因此指标也保持在浮点归约误差范围内；现有空间/运动/切换门槛分别仍为 2/6、4/6 序列通过。实际静态检查为 16/16 序列通过，并保留启动变化诊断。

运行的源码快照、配置及各阶段登记保存在运行目录。当前源码后来补充了独立资产输入路径参数，以及单独调用静态评估、查询构建时的固定精度设置；不改变这次链路已经使用的固定精度数值。完整匹配的运行源码以各阶段快照为准。

`artifacts/v14/*_player_inventory.json` 和 `training_capture_producer_inventory.json` 记录完整构建载荷，覆盖托管程序集和 Shader 资源；执行回执中的单独 EXE 哈希只标识 Windows 启动程序。新 V3 的 ONNX、Compute、权重和契约导出也已完成独立检查，见 `artifacts/v14/backbone_export_current/receipt.json`。

历史匹配候选之间的比较保留在冻结指标里，当前评估不加载历史候选模型。
