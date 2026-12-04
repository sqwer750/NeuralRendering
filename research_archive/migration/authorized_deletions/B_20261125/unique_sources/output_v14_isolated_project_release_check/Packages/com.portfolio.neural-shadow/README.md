# Neural Shadow V14 — Unity 最终模型包

模型固定为 `composite_quality_small_s934702`（V14 small），部署路径为 CompactFull / FP32。V3 是内部冻结的空间特征骨干，不是可选的替代成品。权重、算子校验值见 `model-manifest.json`；运行时不需要 Python、PyTorch、ONNX、Sentis 或研究工程。

“最终模型”表示用户选定的模型版本。历史独立资产评估中的停止稳定性、部分低角度质量及完整帧时间记录仍未通过；本包的接入验证不覆盖这些失败。包不承诺任意平台、材质和相机配置都已达成生产质量门槛。

## 安装到其他项目

已验证配置：Unity **6000.5.5f1**、URP **17.5.0**、Windows / **D3D11**、Forward / Forward+、透视 Base Camera、MSAA 1、固定 render scale。

1. 把本文件夹复制为目标工程 `Packages/com.portfolio.neural-shadow`。或使用 Package Manager 的 **Add package from tarball** 安装交付的 `.tgz`。
2. 在 Project 中选中实际使用的 Universal Renderer Data，执行 **Tools → Neural Shadow → Install on selected URP Renderer**。生成的 Settings 资产保存模型引用和模式。
3. 把需要接收 V14 的不透明 URP Lit 材质复制后改为 **Neural Shadow/V14 Lit**。保留原材质，便于回退。透明、特殊自定义着色器需要单独适配。
4. 在主相机添加 **NeuralShadowControl**，把同一个 Settings 资产拖入 `settings`。勾选 `showSwitch` 可显示 `System cascades / V14` 切换条。也可由已有界面调用 `UseV14(bool)`。
5. 按需要设置 `receiverLayers`，仅筛选接收面。主光阴影图里的投影物仍由 Unity 原管线管理，因此被排除接收的角色仍可在场景地面投影。

系统模式走原 URP 主光级联阴影，V3、V14 均不调度，专用持久资源释放；重新启用、分辨率变化、明显镜头跳转、主光/光源半径/级联数变化会重置历史。模型不使用上一帧最终阴影作为历史，而保存上一帧输入与几何信息。

## 自定义材质接入

运行顺序：URP 主光阴影图 → 半分辨率稀疏输入 → 冻结空间网络 → 原生分辨率输入 → V14 融合 → 材质主光可见度。

`Runtime/Shaders/NeuralShadowSampling.hlsl` 提供 `NSV14Resolve(originalShadow, positionWS, screenUV)`；只替换主光阴影衰减，不乘整屏颜色，不改变云阴影、雾、曝光、环境光或角色专用阴影。

输入着色器需有 `NSV14Sparse` 与 `NSV14Native` LightMode，并沿用 `NeuralShadowInputs.hlsl` 的打包函数。原生输入必须提供当前世界位置、几何法线、真实上一帧位置和稳定表面 ID。刚体用 `UNITY_PREV_MATRIX_M`，有风动/变形的网格须使用相同变形函数的上一帧参数。包内 Lit 与 Terrain 输入文件可作参考。动态生成接收物后调用 `NeuralShadowReceiverRegistry.Refresh()`；自定义代码覆盖 MaterialPropertyBlock 时须保留 `_NSV14ObjectId`。骨骼接收面尚未验收。

水面可使用独立的 `NSV14WaterSparse` / `NSV14WaterNative` 输入及 `NSV14ResolveWater`；CloudWeather 的单一连续湿地水体适配在目标工程内，其分块共享 ID 1，并保存每台相机上一帧波形参数。本包不包含 CloudWeather 的水、植被、地形或角色资源。

## 运行边界与成本

- 主方向光、1/2/4 级联。需要开启主光阴影。保留原阴影图用于模型输入和系统切换。
- 反射/预览相机、正交相机、Overlay、XR、MSAA、多数动态分辨率与非 D3D11 路径使用原系统阴影。Deferred、自定义渲染器、透明 Lit、烘焙混合阴影未经本次验收；不要将它们视作已支持配置。
- Scene View 默认也可使用 V14；关闭 Settings 的 `sceneView` 可节省编辑器资源。多相机各自持有历史，显存随活动相机数量增加。
- 1080p 的场景表面状态约 **319 MiB**；加独立水面状态约 **637 MiB**。包含为地形绑定上限所用的 FP32 可见度/深度合并纹理。这是本包专用持久资源估算，不是整个工程 GPU 内存。还需计入临时输入深度、URP、天气、水与反射资源。
- 当前允许的单边尺寸为 2–4096。超限、缺主光或不支持的相机采用系统阴影。关闭功能会在下一次相机渲染释放网络资源；`ReleaseAll()` 可立即释放。
- `LastStatus`、`ActiveStates`、`AllocatedBytes`、`TryGetOutput` 与 `TryGetInputs` 用于集成诊断。需要重置历史时调用 Settings 的 `ResetHistory()`。

衍生的 URP Lit/Lighting 文件遵守附带 Unity 许可证；见 `ThirdPartyNotices.md`。
