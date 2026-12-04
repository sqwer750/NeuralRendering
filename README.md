# Neural Shadow

用小型神经网络改善 Unity URP 主光阴影的实时渲染项目。  
A real-time rendering project that improves Unity URP main-light shadows with a small neural network.

[中文](#中文) · [English](#english)

---

## 中文

### 项目概况

主光阴影的质量和开销一直很难同时兼顾。级联阴影图在细长遮挡物、接触软化和复杂接收面上容易出现漏光、锯齿或过度模糊；想把 PCSS 的采样数提上去，帧时间又受不了。这个项目尝试用一个小网络修正主光可见度，管线里除模型以外的部分尽量沿用 URP 原有实现。

网络的输入分两部分：V3 骨干先在半分辨率上提取空间特征，V14 融合头再结合当前帧的原生分辨率输入、上一帧的输入与几何信息，以及局部 PCSS32 参考。输出的是主光可见度，用来替换材质中的主光阴影衰减。历史侧只保存上一帧的原始输入和几何，不保存上一帧的最终阴影，这样不会形成递归反馈，也就不需要额外处理拖影和收敛问题。

完整链路大致是：

```text
URP 主光阴影图
  → 半分辨率稀疏输入
  → 冻结 V3 空间网络
  → 原生分辨率输入（几何、法线、历史、PCSS32）
  → V14 融合
  → 材质主光可见度
```

当前选定的模型是 `composite_quality_small_s934702`，FP32 推理。V3 骨干独立冻结，最终 V14 融合头只有 602 个参数（不含骨干）。部署侧只依赖 Unity Compute Shader 和 HLSL，运行时不需要 Python、PyTorch、ONNX Runtime 或 Sentis。

系统级联阴影和 V14 可以在运行时切换，方便直接对比效果；主光、光源半径或级联数变化，以及明显镜头跳转和分辨率变化都会重置历史。

### 仓库结构

```text
neural_shadow/                  Python 训练、评估、导出与校验
├── src/neural_shadow/          包源码（common、backbone_v3、v14）
├── configs/                    采集、训练、评估配置
├── models/                     冻结权重、ONNX、golden 数值测试输入
├── datasets/                   数据清单（JSON/JSONL；数值载荷不在仓库）
├── artifacts/                  评估、复现和导出的 JSON 回执
├── docs/                       架构、契约、复现、验证说明
├── native/                     D3D11 GPU 计时辅助
└── tests/                      Python 回归测试
NeuralRendering/                Unity 工程（采集 Player、演示、GPU 测试）
Packages/com.portfolio.neural-shadow/   正式 UPM 部署包（运行时、Shader、安装器）
research_archive/              历史实验索引、迁移回执和工具（仅元数据）
Run*.cmd                       预构建 Player 的快捷启动脚本
```

### 快速开始

#### Python 环境

仓库不附带 `.venv`，需要先自己准备环境。当前的锁定版本是 Windows + Python 3.13.14，PyTorch 使用 CUDA 13.2 的 wheel：

```text
numpy==2.5.2
torch==2.13.0+cu132
onnx==1.22.0
onnxruntime-gpu==1.29.0
setuptools==84.0.0
```

装好依赖后，在仓库根目录执行：

```powershell
python -m pip install --no-deps -e neural_shadow
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 validate
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 check-inputs --full-reproduction
.\.venv\Scripts\python.exe -m unittest discover -s neural_shadow/tests -v
```

`validate` 和单元测试只依赖仓库内的权重与参考输入，可以正常工作。`check-inputs --full-reproduction` 会检查最终训练分片和补采数据，缺少数据时会明确报告缺失项。`RunShadow.cmd` 是同一份 CLI 的快捷入口。

#### Unity 工程

需要 Unity **6000.5.5f1**、URP **17.5.0**、Windows + D3D11。用 Unity 打开 `NeuralRendering/`，工程已经通过 `NeuralRendering/Packages/manifest.json` 引用了本地包 `file:../../Packages/com.portfolio.neural-shadow`。

接入一个新的工程时：

1. 把 `Packages/com.portfolio.neural-shadow` 复制到目标工程的 `Packages/` 下，或用 Package Manager 安装 tarball。
2. 选中实际使用的 Universal Renderer Data，执行 **Tools → Neural Shadow → Install on selected URP Renderer**。
3. 把需要接收 V14 阴影的不透明 URP Lit 材质复制一份，Shader 改为 **Neural Shadow/V14 Lit**；原材质保留，方便回退。
4. 在主相机上添加 **NeuralShadowControl**，把同一个 Settings 资产拖进 `settings`。勾选 `showSwitch` 可以显示系统级联/V14 的切换条，也可以由现有界面调用 `UseV14(bool)`。
5. 主光阴影需要保持开启，模型用它作为输入；反射相机、预览相机、正交相机、Overlay、XR 和多数动态分辨率路径会自动回退到系统阴影。

UPM 包的细节和限制写在 `Packages/com.portfolio.neural-shadow/README.md` 里，包括材质接入、自定义 Shader、水面适配和显存占用。

#### 演示与采集 Player

`RunV14Final.cmd`、`RunV14Assets.cmd`、`RunV14AssetCapture.cmd`、`RunV14Performance.cmd` 都需要预先构建好的 Player。构建产物没有提交到仓库，脚本默认使用 `output/v14/demo_player/` 下的本地构建；没有构建时脚本会直接退出。构建命令和流程见 `neural_shadow/docs/reproduction.md`。

### 数据与构建产物

仓库提交了数据清单、回执和数值测试输入，但没有提交数据本身：

- `neural_shadow/datasets/` 下约 41 GB 的空间/帧查询、bootstrap 池和教师参考网格只保留在本地。仓库里只有 JSON/JSONL 清单，用来记录输入构成、哈希和域划分。
- 五个域的最终训练分片（112 个 `.pt` 文件）以及 `bootstrap/pool.pt` 不在仓库中。
- `neural_shadow/releases/` 只保留了 `v14_current` 的 UPM 打包回执；V3/V14 Player 构建和 CloudWeather 独立工程都没有提交。
- `research_archive/` 只保留索引、迁移回执和工具脚本，原始实验数据、旧构建和第三方源码副本仍在本地。

因此 `train`、`evaluate`、`reproduce` 这类命令需要先按 `neural_shadow/docs/reproduction.md` 准备采集数据，或者用参数指定已有的数据目录。做模型身份、导入边界和数值回归检查时，仓库自带的内容已经够用。

### 验证状态与限制

已经验证的部分：

- 选定权重和导出算子的 SHA-256 身份、Python 模块导入边界；
- Unity Compute Shader 算子测试：V14 4 项 + V3 8 项 GPU 检查；
- 固定序列 GPU 输出、权重声明、Adam/调度器/随机流断点恢复；
- 从 V3 完整复现链路（新采集 → 初始化训练 → 最终训练 → 四组评估 → 导出）的数值回放；
- 12 个动态验证序列共 540 项冻结指标复核，最大绝对差 5.55e-17；
- 实际静态回归 16/16 序列通过；
- 独立 Player 的 16 帧采集审计和独立资产 3 帧数值审计。

未通过或没有结论的部分：

- 历史独立质量门槛中，空间/运动/切换门槛分别为 2/6、4/6 序列通过；
- 独立资产的停止稳定性和部分低角度质量仍未达标；
- CloudWeather 长时间运行的帧时间和完整帧预算没有取得合格结论。

模型定版是用户对现有误差的接受，不代表上面这些历史门槛已经关闭。当前验证范围是 Windows + D3D11、透视 Base Camera、1/2/4 级联主光阴影、MSAA 1 和固定 render scale；Deferred、透明 Lit、自定义 Renderer、烘焙混合阴影等路径没有在这套模型上验收。1080p 下场景表面状态约 319 MiB，独立水面约 637 MiB，还需要另外计入常规 URP、深度、反射和天气资源。

更完整的记录和已知缺口见 `neural_shadow/docs/validation.md`。

### 文档

- [工程入口与命令](neural_shadow/README.md)
- [代码职责与执行链](neural_shadow/docs/architecture.md)
- [模型与数据契约](neural_shadow/docs/contracts.md)
- [复现步骤与缺失输入](neural_shadow/docs/reproduction.md)
- [验证证据与限制](neural_shadow/docs/validation.md)
- [历史归档索引](research_archive/README.md)
- [UPM 包说明](Packages/com.portfolio.neural-shadow/README.md)

### 关于仓库历史

这个仓库的 Git 历史是按当前工程状态重新整理的发布历史，不是完整的开发过程。V3 到 V14 的阶段性实验、失败构建和旧采集没有进入公开仓库，只在本地 `research_archive/` 保留了索引、哈希和迁移回执。这样公开仓库能保持可读，具体数值证据可以在本地归档里追溯。

### 许可

- 代码、脚本、配置、文档和模型权重采用 MIT 许可证，见 [LICENSE](LICENSE)。
- `NeuralRendering/Assets/` 中的演示与采集资产由项目作者制作或购买，可随本仓库分发；Unity/URP 衍生文件遵循 [ThirdPartyNotices.md](Packages/com.portfolio.neural-shadow/ThirdPartyNotices.md) 与 [Unity-URP-LICENSE.md](Packages/com.portfolio.neural-shadow/Unity-URP-LICENSE.md)。
- 数据集、Player 构建和第三方研究参考不计入本仓库的再分发范围。

---

## English

### Overview

Main-light shadows are a hard quality/performance trade-off. Cascaded shadow maps tend to leak light, alias, or over-blur around thin occluders, contact regions, and complex receivers, while raising PCSS sample counts quickly eats the frame budget. This project applies a small neural network to correct main-light visibility; everything around the model stays as close to the stock URP pipeline as possible.

The network takes two kinds of input. A frozen V3 backbone extracts spatial features at half resolution, then a V14 fusion head combines the current frame's native-resolution inputs with the previous frame's inputs and geometry, plus a local PCSS32 reference. The output is main-light visibility, which replaces the material's main-light shadow attenuation. The history path stores only the previous frame's raw inputs and geometry, never the previous frame's final shadow, so there is no recursive feedback to fight against and no extra smearing/convergence handling.

The full chain looks roughly like this:

```text
URP main-light shadow map
  → half-resolution sparse input
  → frozen V3 spatial network
  → native-resolution input (geometry, normals, history, PCSS32)
  → V14 fusion
  → material main-light visibility
```

The selected model is `composite_quality_small_s934702`, running in FP32. The V3 backbone is frozen and kept independent; the final V14 fusion head only has 602 parameters (excluding the backbone). The deployment side needs only Unity compute shaders and HLSL — no Python, PyTorch, ONNX Runtime, or Sentis at runtime.

System cascades and V14 can be switched at runtime for direct comparison. The history is reset when the main light, light radius, or cascade count changes, and on obvious camera jumps or resolution changes.

### Repository layout

```text
neural_shadow/                  Python training, evaluation, export and validation
├── src/neural_shadow/          package source (common, backbone_v3, v14)
├── configs/                    capture, training and evaluation configs
├── models/                     frozen weights, ONNX, golden numerical test inputs
├── datasets/                   data manifests (JSON/JSONL; numerical payloads are not in the repo)
├── artifacts/                  JSON receipts for evaluation, reproduction and export
├── docs/                       architecture, contracts, reproduction and validation notes
├── native/                     D3D11 GPU timing helper
└── tests/                      Python regression tests
NeuralRendering/                Unity project (capture player, demo, GPU tests)
Packages/com.portfolio.neural-shadow/   production UPM package (runtime, shaders, installer)
research_archive/               historical experiment index, migration receipts and tools (metadata only)
Run*.cmd                        shortcut launchers for prebuilt players
```

### Getting started

#### Python environment

The repository does not ship a `.venv`; prepare one first. The locked versions target Windows + Python 3.13.14 with the CUDA 13.2 PyTorch wheel:

```text
numpy==2.5.2
torch==2.13.0+cu132
onnx==1.22.0
onnxruntime-gpu==1.29.0
setuptools==84.0.0
```

From the repository root:

```powershell
python -m pip install --no-deps -e neural_shadow
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 validate
.\.venv\Scripts\python.exe -B -m neural_shadow.v14 check-inputs --full-reproduction
.\.venv\Scripts\python.exe -m unittest discover -s neural_shadow/tests -v
```

`validate` and the unit tests only need the weights and reference inputs included in the repo, so they run out of the box. `check-inputs --full-reproduction` inspects the final training shards and recapture data and reports exactly what is missing. `RunShadow.cmd` is a shortcut for the same CLI.

#### Unity project

Requires Unity **6000.5.5f1**, URP **17.5.0**, Windows + D3D11. Open `NeuralRendering/` in Unity; the project already references the local package `file:../../Packages/com.portfolio.neural-shadow` through `NeuralRendering/Packages/manifest.json`.

To integrate into another project:

1. Copy `Packages/com.portfolio.neural-shadow` into the target project's `Packages/`, or install the tarball through Package Manager.
2. Select the Universal Renderer Data actually in use and run **Tools → Neural Shadow → Install on selected URP Renderer**.
3. Duplicate the opaque URP Lit materials that should receive V14 shadows and change their shader to **Neural Shadow/V14 Lit**. Keep the originals so the switch can be reverted.
4. Add **NeuralShadowControl** to the main camera and drag the same Settings asset into `settings`. Enable `showSwitch` to get the system-cascades/V14 switch bar, or call `UseV14(bool)` from existing UI.
5. Main-light shadows must stay enabled, since the model consumes them as input. Reflection cameras, preview cameras, orthographic cameras, Overlay, XR, and most dynamic-resolution paths automatically fall back to system shadows.

Package details and limits — material integration, custom shaders, water adaptation, memory usage — are documented in `Packages/com.portfolio.neural-shadow/README.md`.

#### Demo and capture players

`RunV14Final.cmd`, `RunV14Assets.cmd`, `RunV14AssetCapture.cmd`, and `RunV14Performance.cmd` all expect prebuilt players. Builds are not committed; the scripts use the local `output/v14/demo_player/` build and exit if it is missing. Build commands and flow are in `neural_shadow/docs/reproduction.md`.

### Data and build artifacts

The repository includes data manifests, receipts, and numerical test inputs — but not the data itself:

- The roughly 41 GB of spatial/frame queries, the bootstrap pool, and teacher reference meshes under `neural_shadow/datasets/` stay local. The repo keeps only JSON/JSONL manifests that record input composition, hashes, and domain splits.
- The final training shards for the five domains (112 `.pt` files) and `bootstrap/pool.pt` are not included.
- `neural_shadow/releases/` only keeps the UPM packaging receipt for `v14_current`; V3/V14 player builds and the standalone CloudWeather project are not committed.
- `research_archive/` keeps only indices, migration receipts, and tooling. Raw experiment data, old builds, and third-party source copies remain local.

As a result, `train`, `evaluate`, and `reproduce` require prepared capture data as described in `neural_shadow/docs/reproduction.md`, or an existing data directory passed explicitly. Model identity, import-boundary, and numerical-regression checks work with what the repo already contains.

### Validation status and limits

What has been verified:

- SHA-256 identity of the selected checkpoint and exported operators, plus Python module import boundaries;
- Unity compute shader tests: 4 V14 checks and 8 V3 GPU checks;
- fixed-sequence GPU output, weight-declaration checks, and resume of Adam/scheduler/random streams;
- numerical replay of the full V3→V14 reproduction chain (recapture → bootstrap training → final training → four evaluation groups → export);
- 540 frozen metrics across 12 dynamic validation sequences, maximum absolute difference 5.55e-17;
- static regression passed 16/16 sequences;
- 16-frame capture audit of the standalone player and 3-frame numerical audit of independent assets.

What is still failing or unqualified:

- among the historical independent quality gates, the spatial/motion/transition gates pass 2/6 and 4/6 sequences respectively;
- stop stability and part of the low-angle quality on independent assets are still below the gate;
- long-run CloudWeather frame time and the full frame budget have no qualified result.

Model finalization means the user accepted the current error level; it does not mean those historical gates are closed. The verified configuration is Windows + D3D11, perspective Base Camera, 1/2/4 main-light cascades, MSAA 1, and fixed render scale. Deferred, transparent Lit, custom renderers, and baked mixed shadows are not validated with this model. At 1080p the scene surface state is about 319 MiB, and the standalone water adds about 637 MiB, on top of the usual URP, depth, reflection, and weather resources.

See `neural_shadow/docs/validation.md` for the full record and known gaps.

### Documentation

- [Project entry and commands](neural_shadow/README.md)
- [Code responsibilities and execution chain](neural_shadow/docs/architecture.md)
- [Model and data contracts](neural_shadow/docs/contracts.md)
- [Reproduction steps and missing inputs](neural_shadow/docs/reproduction.md)
- [Validation evidence and limits](neural_shadow/docs/validation.md)
- [Research archive index](research_archive/README.md)
- [UPM package notes](Packages/com.portfolio.neural-shadow/README.md)

### A note on repository history

The Git history here is a publishing history rebuilt from the current project state, not the full development history. The V3-to-V14 experiments, failed builds, and old captures were left out of the public repository; only the index, hashes, and migration receipts remain in the local `research_archive/`. This keeps the public repo readable while the numerical evidence stays traceable in the local archive.

### License

- Code, scripts, configs, documentation, and model weights are under the MIT license; see [LICENSE](LICENSE).
- Demo and capture assets under `NeuralRendering/Assets/` were created or purchased by the project author and may be redistributed with this repository. Unity/URP-derived files follow [ThirdPartyNotices.md](Packages/com.portfolio.neural-shadow/ThirdPartyNotices.md) and [Unity-URP-LICENSE.md](Packages/com.portfolio.neural-shadow/Unity-URP-LICENSE.md).
- Datasets, player builds, and third-party research references are not part of this repository's redistribution.
