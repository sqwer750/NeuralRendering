# 代码职责与执行链

```text
冻结 V3 权重 + 独立采集协议
  → 采集空间对、连续帧与教师参考
  → bootstrap_data.build_bootstrap_dataset
  → bootstrap_training.train_temporal_bootstrap（441 参数）
  → training.train_final_fusion（602 参数，V3 继续冻结）
  → evaluation / export
  → Unity 包数值一致性验证与独立 Player
```

| 位置 | 职责 |
|---|---|
| `src/neural_shadow/common` | 原子 JSON、文件身份、浮点编码、当前源码登记和随机初始化 |
| `src/neural_shadow/backbone_v3/model.py` | V3 空间网络；不导入早期模型 |
| `src/neural_shadow/backbone_v3/inference.py` | 冻结骨干与精度明确的原生重建 |
| `src/neural_shadow/backbone_v3/training.py` | 保留 V3 正式数据训练与验证能力 |
| `src/neural_shadow/v14/bootstrap_model.py` | 初始化阶段融合头 |
| `src/neural_shadow/v14/fusion_model.py` | 最终 small 头，包含有界空间修正 |
| `src/neural_shadow/v14/feature_pipeline.py` | 空间特征、表面重投影、历史可靠性、初始化/最终特征差异 |
| `src/neural_shadow/v14/query_sampling.py` | 区域分层与配对查询抽样 |
| `src/neural_shadow/v14/bootstrap_data.py` | 初始化数据课程：空间查询加连续三帧/保持/重置监督 |
| `src/neural_shadow/v14/query_data.py` | 当前五域分片加载与原始采集重建 |
| `src/neural_shadow/v14/losses.py` | 两阶段分别归一化，空间/时序/停止/静态质量损失 |
| `src/neural_shadow/v14/checkpoints.py` | 优化器、调度器、随机流与模型的成套续训 |
| `src/neural_shadow/v14/training.py` | 固定最终配方，不遍历候选矩阵 |
| `src/neural_shadow/v14/pipeline.py` | `reproduce_from_v3` 串联新初始化、最终训练、四类评估、权重差异比较和导出 |
| `src/neural_shadow/v14/evaluation.py` | 完整序列质量、停止变化与静态回归 |
| `src/neural_shadow/v14/independent_evaluation.py` | 独立资产的数值评估与缺失缓冲检查 |
| `src/neural_shadow/v14/capture.py` / `capture_audit.py` | 独立 Player 调用、配置身份、调度/教师参考/几何数值审计 |
| `src/neural_shadow/v14/export.py` | 权重声明和完整算子一致性输入 |
| `src/neural_shadow/v14/packaging.py` | 从唯一 UPM 源码打包，不从研究场景复制部署算子 |
| `src/neural_shadow/v14/validation.py` | 当前模型、输入完整性和导入边界 |

当前依赖方向为 `common → backbone_v3 / v14`；V14 的输入读取与骨干模型均不需要历史包。`models/`、`datasets/` 保存正式输入；`artifacts/v14/<run-id>/` 保存新的运行结果。历史路径只能出现在来源说明中，不能用于查找代码或数据。

Unity 中，正式模型、Shader 和运行时资源管理归 UPM 包所有。工程 `Assets/NeuralShadow/Runtime/Capture` 负责采集、教师、场景生成与演示，不再包含另一套正式 V14 推理器。采集使用的不同内容规则按基础布局、扩展布局、困难布局和复合布局命名；冻结清单里的 `content_version`、资源 ID 保留其原数据含义。

`V14ProjectBuilder.BuildCapturePlayer` 构建训练数据采集工具；`BuildDemoPlayer` 构建当前演示和独立资产验证工具。`IndependentAssetCapture` 直接读取唯一 UPM 实现的输入与预测，另一台被排除模型调度的参考相机生成教师，避免教师采样污染模型历史。`IndependentAssetPresentation` 记录当前系统级联与 V14 的帧时间；`CameraGpuTimer` 和 `native/camera_gpu_timer.cpp` 只承担 D3D11 计时，不参与模型推理。

启动入口按用途区分：`RunV14Final.cmd` 查看复合场景，`RunV14Assets.cmd` 查看独立资产，`RunV14AssetCapture.cmd <新目录>` 采集独立资产数值，`RunV14Performance.cmd <新目录>` 运行需要正常可见窗口的性能记录。`RunV14CloudWeather.cmd` 和 `RunV3Demo.cmd` 打开保留的冻结发布包，不承担当前源码训练或导出。
