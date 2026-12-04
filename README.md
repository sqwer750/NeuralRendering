# Neural Shadow: V3 backbone and V14 small

当前主线是冻结 V3 空间骨干与用户选定的 V14 small `composite_quality_small_s934702`。历史实验集中保存在 `research_archive/`，不参与 Python 导入、Unity 编译、训练输入解析或导出。

- [当前工程入口](neural_shadow/README.md)
- [代码职责与执行链](neural_shadow/docs/architecture.md)
- [模型与数据契约](neural_shadow/docs/contracts.md)
- [复现命令与缺失输入](neural_shadow/docs/reproduction.md)
- [验证证据与限制](neural_shadow/docs/validation.md)
- [历史归档入口](research_archive/README.md)

`NeuralRendering/` 是当前 Unity 采集、演示、验证工程；`Packages/com.portfolio.neural-shadow/` 是唯一的正式部署源码。

命令入口为 `RunShadow.cmd`；完整训练使用 `reproduce --output <新目录>`。`RunV14Final.cmd` 打开当前复合演示，`RunV14Assets.cmd` 打开独立资产查看器。训练、评估、导出和独立资产验证命令集中在复现文档中。

## 许可

- 代码、脚本、配置、文档与模型权重采用 MIT 许可证，见 [LICENSE](LICENSE)。
- `NeuralRendering/Assets/` 中的演示与采集资产由项目作者提供，可随本仓库分发；Unity/URP 衍生文件遵循 [ThirdPartyNotices.md](Packages/com.portfolio.neural-shadow/ThirdPartyNotices.md) 与 [Unity-URP-LICENSE.md](Packages/com.portfolio.neural-shadow/Unity-URP-LICENSE.md) 的说明。
- 数值数据集与 Player 构建体积过大，不随仓库分发；复现所需的缺失输入与步骤见[复现文档](neural_shadow/docs/reproduction.md)。
