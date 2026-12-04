# 当前 V14 small 工程

主线只包含 V3 骨干、初始化融合头训练、最终 V14 small 训练、质量评估、导出与 Unity 验证。V14 的 large、其他损失/数据组合和其他阶段的实验均被移动到了历史归档中。

在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 validate
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 --help
```

Python 包已经安装到当前 `.venv`。另一环境安装使用 `python -m pip install --no-deps -e neural_shadow`，应先按保留的 `requirements.lock` 准备相同平台和依赖。安装新环境本身不构成训练复现证明。

1. 读 [架构](docs/architecture.md)，了解每个模块的职责。
2. 读 [契约](docs/contracts.md)，了解输入、两个融合头和随机流。
3. 按 [复现步骤](docs/reproduction.md) 执行需要的阶段。
4. 在 [验证记录](docs/validation.md) 中区分已经验证与仍待验证的内容。

模型定版表示接受现有误差，不代表原有停止、低角度和独立资产质量门槛已经全部通过。重组不改变这些结论。
