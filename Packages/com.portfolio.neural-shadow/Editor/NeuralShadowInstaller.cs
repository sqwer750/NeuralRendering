using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering.Universal;

namespace NeuralShadow.V14.Editor
{
    public static class NeuralShadowInstaller
    {
        // 为当前选中的渲染器配置安装神经阴影功能。
        [MenuItem("Tools/Neural Shadow/Install on selected URP Renderer")]
        public static void InstallSelected()
        {
            var renderer=Selection.activeObject as UniversalRendererData;
            if(renderer==null)throw new InvalidOperationException("Select the project's Universal Renderer Data asset first.");
            var feature=renderer.rendererFeatures.OfType<NeuralShadowRendererFeature>().FirstOrDefault();
            if(feature==null)
            {
                feature=ScriptableObject.CreateInstance<NeuralShadowRendererFeature>();feature.name="Neural Shadow V14";
                AssetDatabase.AddObjectToAsset(feature,renderer);renderer.rendererFeatures.Add(feature);
            }
            if(feature.settings==null)
            {
                var settings=ScriptableObject.CreateInstance<NeuralShadowSettings>();settings.mode=ShadowMode.V14;
                settings.spatialNetwork=AssetDatabase.LoadAssetAtPath<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/SparseV3Network.compute");
                settings.fusionNetwork=AssetDatabase.LoadAssetAtPath<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14Compact.compute");
                var directory=Path.GetDirectoryName(AssetDatabase.GetAssetPath(renderer)).Replace('\\','/');
                AssetDatabase.CreateAsset(settings,AssetDatabase.GenerateUniqueAssetPath(directory+"/NeuralShadowV14Settings.asset"));feature.settings=settings;
            }
            feature.SetActive(true);EditorUtility.SetDirty(feature);EditorUtility.SetDirty(renderer);AssetDatabase.SaveAssetIfDirty(renderer);Selection.activeObject=feature.settings;
            Debug.Log("V14 installed. Use Neural Shadow/V14 Lit for supported opaque receivers; custom shaders need the receiver/input-pass adapter. Add NeuralShadowControl to a camera and assign these settings for the runtime switch.");
        }
        // 检查当前选择是否满足安装条件，控制编辑器菜单可用性。
        [MenuItem("Tools/Neural Shadow/Install on selected URP Renderer",true)]
        static bool CanInstall()=>Selection.activeObject is UniversalRendererData;
    }
}
