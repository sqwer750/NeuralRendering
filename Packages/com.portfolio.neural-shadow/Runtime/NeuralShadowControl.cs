using UnityEngine;

namespace NeuralShadow.V14
{
    [DisallowMultipleComponent]
    public sealed class NeuralShadowControl : MonoBehaviour
    {
        public NeuralShadowSettings settings;
        public bool showSwitch = true;
        public ShadowMode Mode {get=>settings!=null?settings.mode:ShadowMode.SystemCascades;set{if(settings!=null)settings.SetMode(value);}}
        // 将阴影控制切换到 V14 神经阴影路径。
        public void UseV14(bool enabled) => Mode=enabled?ShadowMode.V14:ShadowMode.SystemCascades;
        // 绘制当前演示的控制界面与运行信息。
        void OnGUI()
        {
            if(!showSwitch || settings==null) return;
            GUILayout.BeginArea(new Rect(12,Mathf.Max(12,Screen.height-112),280,100),GUI.skin.box);
            GUILayout.Label("Scene shadows / V14 final");
            int selected=GUILayout.Toolbar((int)Mode,new[]{"System cascades","V14"});
            Mode=(ShadowMode)selected;
            GUILayout.Label(NeuralShadowRendererFeature.LastStatus);
            GUILayout.EndArea();
        }
    }
}
