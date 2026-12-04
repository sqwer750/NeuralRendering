# 复现步骤

所有命令从仓库根目录运行。当前保留选定模型、V3 骨干及 112 个最终训练分片。本轮用当前独立采集工具重新采得 1024 帧空间配对和 512 帧连续运动，两组均通过数值审计。

先检查现有输入和当前实现：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 validate
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 check-inputs --full-reproduction
.\.venv\Scripts\python.exe -B -m unittest discover -s neural_shadow/tests -v
```

Unity 使用 `E:/unity/unity6.5edit/Editor/Unity.exe`（6000.5.5f1）。工程的本地 UPM 包引用指向仓库 `Packages/com.portfolio.neural-shadow`。批处理入口为 `NeuralShadow.Editor.V14ProjectBuilder.BuildCapturePlayer`，参数 `-captureBuildDirectory` 指向新的完整构建目录。采集必须有可用 D3D11 与 Unity 许可证。

使用现有合格补采和正式训练分片，一条命令从 V3 特征重建初始化、训练最终头、评估四组数据、比较定版模型并导出：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 reproduce --output neural_shadow/artifacts/v14/my_reproduction
```

输出目录必须不存在。运行记录保存当前源码、环境、配方、输入哈希、模型/优化器/调度器/随机状态及比较结果。默认使用 `datasets/v14/bootstrap` 中已有的查询。默认查询尚未生成，或显式传入 `--spatial-capture`、`--temporal-capture` 时，在本次输出下构建 `bootstrap_dataset/`。两种采集路径可分别指定，其余使用采集计划中的默认值。`--bootstrap-dataset` 用于指定已有的查询数据集，与采集路径参数互斥。`--query-manifest` 用于指定最终训练分片。运行的 `inputs.json` 记录实际使用的查询清单及其哈希。

`check-inputs --full-reproduction` 可接受相同的输入参数，检查最终训练分片和本次训练将使用的 bootstrap 查询或原始采集。

分阶段操作等价于：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 prepare-data --kind bootstrap --output neural_shadow/datasets/v14/bootstrap
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 train-bootstrap --output neural_shadow/artifacts/v14/bootstrap
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 train --output neural_shadow/artifacts/v14/from_v3_final
```

最终训练默认读取上一步的新初始化权重。也可用 `train --initial-checkpoint <新初始化权重>` 明确指定。旧初始化权重已移入归档，仅用于历史数值回放，不属于当前模型输入。

在另一台机器或需要重新补采时，先构建当前 Capture Player，再选择新的采集目录，避免覆盖已有数据：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 capture --profile spatial_pairs --output neural_shadow/datasets/v14/my_capture/spatial_pairs
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 capture --profile bootstrap_motion --output neural_shadow/datasets/v14/my_capture/bootstrap_motion
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 prepare-data --kind bootstrap --spatial-capture neural_shadow/datasets/v14/my_capture/spatial_pairs --temporal-capture neural_shadow/datasets/v14/my_capture/bootstrap_motion --output neural_shadow/datasets/v14/my_bootstrap
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 reproduce --bootstrap-dataset neural_shadow/datasets/v14/my_bootstrap --output neural_shadow/artifacts/v14/my_recaptured_reproduction
```

`capture` 自动检查 Player 的 `capture_render_settings.json` 与当前固定设置一致，并审计完整输出；当前底层 Player 参数为 `-captureOutput`。审计包括接收面严格二值、接收面内部几何、教师收敛、重复性和模型调度，不代替完整独立 CPU 投影验证。

重新构建全部最终查询域时，还需要 `capture_plan.json` 中的 expanded_motion 和 hard_motion 原始训练采集。使用 `prepare-data --kind final --output <新目录>` 构建新分片与清单；若另建了一整套采集根目录，用 `--capture-root <新采集根目录>`，子目录名沿用 spatial_pairs、bootstrap_motion、expanded_motion、hard_motion、composite_motion。对已有浮点采集可运行 `audit-capture --capture <目录> --split training`。训练通过 `--query-manifest <新目录/manifest.json>` 显式绑定新分片；原有分片不覆盖。

评估、导出与打包：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 evaluate --domain composite_motion --output neural_shadow/artifacts/v14/evaluation_composite
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 evaluate --domain expanded_motion --output neural_shadow/artifacts/v14/evaluation_expanded
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 evaluate --domain static_regression --output neural_shadow/artifacts/v14/evaluation_static
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 evaluate --domain static_native --output neural_shadow/artifacts/v14/evaluation_static_native_new
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 export --fixtures --output neural_shadow/artifacts/v14/export
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 package-unity --output neural_shadow/releases/my_v14_package
```

评估默认使用选定模型，可用 `--checkpoint` 传入新权重以同时报告相对定版结果。原生基础动态回归需重采 base_validation，不能用 PNG 替代数值缓冲。

采集中的 FP16 隐藏层存储属于被冻结的数据生成口径；当前 UPM 正式部署的默认路径仍为 FP32。补采可能与旧采集存在数值差异，重训按相同配方比较张量与指标，不承诺产生相同序列化文件字节。

独立资产的完整重新采集与评估使用：

```powershell
.\RunV14AssetCapture.cmd neural_shadow/artifacts/v14/my_asset_capture
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 evaluate --domain independent_assets --capture neural_shadow/artifacts/v14/my_asset_capture --output neural_shadow/artifacts/v14/my_asset_quality
```

采集工具保存当前 UPM 预测、V3/PCSS32 输入、几何/运动、独立教师和每帧收敛信息。教师使用单独的参考相机，运行时检查其没有增加模型调度次数。`RunV14Performance.cmd <新目录>` 必须在正常可见的窗口运行，记录当前系统级联与 V14 的完整帧及相机 GPU 时间；遮挡、最小化、缺失 GPU 数据会使采集无效。
