using UnityEngine;

namespace NeuralShadow.V14
{
    public enum ShadowMode { SystemCascades, V14 }

    [CreateAssetMenu(menuName="Rendering/Neural Shadow V14 Settings")]
    public sealed class NeuralShadowSettings : ScriptableObject
    {
        public ShadowMode mode = ShadowMode.SystemCascades;
        [Range(0,5)] public float lightRadiusDegrees = .27f;
        public LayerMask receiverLayers = ~0;
        public bool sceneView = true;
        public ComputeShader spatialNetwork;
        public ComputeShader fusionNetwork;
        [System.NonSerialized] public int revision;
        // 切换当前阴影或实验模式，并同步相关状态。
        public void SetMode(ShadowMode value) { if (mode==value) return; mode=value; revision++; }
        // 将历史标记为无效，使下一次推理从当前帧重新开始。
        public void ResetHistory() { revision++; }
        // 在编辑器参数变化时检查并约束配置值。
        void OnValidate() { revision++; }
    }
}
