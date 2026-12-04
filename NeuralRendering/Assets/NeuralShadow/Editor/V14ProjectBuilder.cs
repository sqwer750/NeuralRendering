using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEditor.Build.Reporting;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using NeuralShadow.V14;
using NeuralShadow.Capture;
namespace NeuralShadow.Editor
{
    public static class V14ProjectBuilder
    {
        const string Folder="Assets/NeuralShadow/Generated";
        [Serializable] sealed class CaptureSettings
        {
            public Vector3 cascade_splits;
            public float shadow_depth_bias,shadow_normal_bias,sun_intensity,sun_depth_bias,sun_normal_bias,shadow_distance,render_scale;
            public int shadow_resolution,shadow_cascades,msaa;
        }
        static CaptureSettings Settings()=>JsonUtility.FromJson<CaptureSettings>(File.ReadAllText("../neural_shadow/configs/v14/unity_capture_settings.json"));
        static T Asset<T>(string path) where T:UnityEngine.Object => AssetDatabase.LoadAssetAtPath<T>(path);
        static UniversalRenderPipelineAsset Pipeline(string name,ScriptableRendererFeature feature)
        {
            Directory.CreateDirectory(Folder);AssetDatabase.Refresh();
            string rendererPath=Folder+"/"+name+"Renderer.asset";
            var renderer=Asset<UniversalRendererData>(rendererPath);
            if(renderer==null){renderer=UnityEngine.Object.Instantiate(Asset<UniversalRendererData>("Assets/NeuralShadow/Settings/CaptureRendererTemplate.asset"));AssetDatabase.CreateAsset(renderer,rendererPath);}
            renderer.renderingMode=RenderingMode.ForwardPlus;renderer.intermediateTextureMode=IntermediateTextureMode.Auto;
            foreach(var old in renderer.rendererFeatures)if(old!=null)UnityEngine.Object.DestroyImmediate(old,true);
            renderer.rendererFeatures.Clear();EditorUtility.CopySerialized(Asset<UniversalRendererData>("Assets/NeuralShadow/Settings/CaptureRendererTemplate.asset"),renderer);renderer.name=name+"Renderer";
            feature.name=name;AssetDatabase.AddObjectToAsset(feature,renderer);renderer.rendererFeatures.Add(feature);EditorUtility.SetDirty(renderer);
            string pipelinePath=Folder+"/"+name+"Pipeline.asset";
            var pipeline=Asset<UniversalRenderPipelineAsset>(pipelinePath);
            if(pipeline==null){pipeline=UnityEngine.Object.Instantiate(Asset<UniversalRenderPipelineAsset>("Assets/NeuralShadow/Settings/CapturePipelineTemplate.asset"));AssetDatabase.CreateAsset(pipeline,pipelinePath);}
            EditorUtility.CopySerialized(Asset<UniversalRenderPipelineAsset>("Assets/NeuralShadow/Settings/CapturePipelineTemplate.asset"),pipeline);pipeline.name=name+"Pipeline";
            var pipelineSerialized=new SerializedObject(pipeline);var rendererList=pipelineSerialized.FindProperty("m_RendererDataList");rendererList.arraySize=1;rendererList.GetArrayElementAtIndex(0).objectReferenceValue=renderer;pipelineSerialized.FindProperty("m_DefaultRendererIndex").intValue=0;pipelineSerialized.ApplyModifiedPropertiesWithoutUndo();
            var config=Settings();pipeline.shadowCascadeCount=config.shadow_cascades;pipeline.mainLightShadowmapResolution=config.shadow_resolution;pipeline.shadowDistance=config.shadow_distance;
            pipeline.cascade4Split=config.cascade_splits;pipeline.shadowDepthBias=config.shadow_depth_bias;pipeline.shadowNormalBias=config.shadow_normal_bias;
            pipeline.supportsCameraDepthTexture=true;pipeline.supportsCameraOpaqueTexture=true;pipeline.msaaSampleCount=config.msaa;pipeline.renderScale=config.render_scale;
            GraphicsSettings.defaultRenderPipeline=pipeline;
            int priorQuality=QualitySettings.GetQualityLevel();for(int i=0;i<QualitySettings.names.Length;i++){QualitySettings.SetQualityLevel(i,false);QualitySettings.renderPipeline=pipeline;}QualitySettings.SetQualityLevel(priorQuality,false);
            EditorUtility.SetDirty(pipeline);AssetDatabase.SaveAssets();return pipeline;
        }
        static Camera CameraAndLight(out Light sun)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var view=new GameObject("Main Camera").AddComponent<Camera>();view.tag="MainCamera";
            view.clearFlags=CameraClearFlags.SolidColor;view.backgroundColor=Color.clear;RenderSettings.skybox=null;
            view.gameObject.AddComponent<UniversalAdditionalCameraData>();view.nearClipPlane=.1f;view.farClipPlane=200;
            var config=Settings();sun=new GameObject("Directional Light").AddComponent<Light>();sun.type=LightType.Directional;sun.shadows=LightShadows.Hard;sun.intensity=config.sun_intensity;sun.shadowBias=config.sun_depth_bias;sun.shadowNormalBias=config.sun_normal_bias;
            sun.transform.rotation=Quaternion.Euler(45,-30,0);RenderSettings.sun=sun;RenderSettings.ambientLight=Color.gray;
            return view;
        }
        static void Build(string scene,string directory,string executable)
        {
            if(Directory.Exists(directory))throw new IOException("Choose a new build directory: "+directory);
            Directory.CreateDirectory(directory);PlayerSettings.runInBackground=true;PlayerSettings.enableFrameTimingStats=true;
            var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions{scenes=new[]{scene},locationPathName=Path.Combine(directory,executable),target=BuildTarget.StandaloneWindows64,options=BuildOptions.Development});
            File.Copy("../neural_shadow/configs/v14/unity_capture_settings.json",Path.Combine(directory,"capture_render_settings.json"));
            File.WriteAllText(Path.Combine(directory,"build_receipt.json"),"{\"result\":\""+report.summary.result+"\",\"errors\":"+report.summary.totalErrors+"}");
            if(report.summary.result!=BuildResult.Succeeded)throw new InvalidOperationException("Player build failed");
        }
        public static void BuildCapturePlayer()
        {
            try
            {
                var feature=ScriptableObject.CreateInstance<BackboneCaptureRendererFeature>();
                Pipeline("Capture",feature);var view=CameraAndLight(out var sun);
                var shader=Asset<Shader>("Assets/NeuralShadow/Shaders/Capture/ShadowCapture.shader");
                if(shader==null||ShaderUtil.ShaderHasError(shader))throw new InvalidOperationException("Capture shader is missing or failed to compile");
                var receiver=new Material(shader);receiver.SetFloat("_NSStudyReceiver",1);
                var caster=new Material(shader);caster.SetFloat("_NSStudyReceiver",0);
                AssetDatabase.CreateAsset(receiver,Folder+"/CaptureReceiver.mat");AssetDatabase.CreateAsset(caster,Folder+"/CaptureCaster.mat");
                var context=view.gameObject.AddComponent<ShadowCaptureContext>();context.sun=sun;context.receiverMaterial=receiver;context.casterMaterial=caster;
                var camera=view.gameObject.AddComponent<BackboneCaptureCamera>();camera.size=new Vector2Int(960,540);camera.useCompute=true;
                var binding=view.gameObject.AddComponent<BackboneCaptureBinding>();binding.feature=feature;
                binding.modelContract=Asset<TextAsset>("Assets/NeuralShadow/Models/v3_backbone.contract.json");
                binding.backboneKernel=Asset<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/SparseV3Network.compute");binding.BindBackbone();
                var capture=view.gameObject.AddComponent<ShadowDatasetCapture>();capture.diagnosticShader=shader;
                capture.accumulator=Asset<ComputeShader>("Assets/NeuralShadow/Shaders/Capture/ReferenceShadowAccumulate.compute");
                string scene=Folder+"/V14Capture.unity";EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),scene);AssetDatabase.SaveAssets();
                Build(scene,Path.GetFullPath(CaptureArguments.Arg("-captureBuildDirectory")),"NeuralShadowCapture.exe");EditorApplication.Exit(0);
            }catch(Exception e){Debug.LogException(e);EditorApplication.Exit(1);}
        }
        public static void BuildDemoPlayer()
        {
            try
            {
                var settings=ScriptableObject.CreateInstance<NeuralShadowSettings>();
                settings.mode=ShadowMode.V14;
                settings.spatialNetwork=Asset<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/SparseV3Network.compute");
                settings.fusionNetwork=Asset<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14Compact.compute");
                AssetDatabase.CreateAsset(settings,Folder+"/V14Settings.asset");
                var feature=ScriptableObject.CreateInstance<NeuralShadowRendererFeature>();feature.settings=settings;
                var pipeline=Pipeline("V14Demo",feature);var view=CameraAndLight(out var sun);
                var material=new Material(Shader.Find("Neural Shadow/V14 Lit"));AssetDatabase.CreateAsset(material,Folder+"/V14Material.mat");
                var demo=view.gameObject.AddComponent<V14DemoController>();demo.sun=sun;demo.receiver=material;demo.caster=material;demo.settings=settings;demo.feature=feature;demo.pipeline=pipeline;
                demo.manifest=Asset<TextAsset>("Assets/NeuralShadow/Models/demo_manifest.json");
                demo.independentManifest=Asset<TextAsset>("Assets/NeuralShadow/Models/independent_protocol.json");
                demo.independentModels=new[]{Asset<GameObject>("Assets/资产/公园长椅/tripo_convert_b9b13bd3-d1ae-4c4c-aa93-99f6c4a55467.fbx"),Asset<GameObject>("Assets/资产/滑板/滑板.fbx"),Asset<GameObject>("Assets/资产/秋千/秋千.fbx")};
                var assets=view.gameObject.AddComponent<IndependentAssetCapture>();assets.demo=demo;
                assets.accumulator=Asset<ComputeShader>("Assets/NeuralShadow/Shaders/Capture/ReferenceShadowAccumulate.compute");
                assets.diagnosticShader=Asset<Shader>("Assets/NeuralShadow/Shaders/Capture/ShadowCapture.shader");
                string scene=Folder+"/V14Demo.unity";EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),scene);AssetDatabase.SaveAssets();
                EditorBuildSettings.scenes=new[]{new EditorBuildSettingsScene(scene,true)};
                Build(scene,Path.GetFullPath(CaptureArguments.Arg("-demoBuildDirectory")),"NeuralShadowV14.exe");EditorApplication.Exit(0);
            }catch(Exception e){Debug.LogException(e);EditorApplication.Exit(1);}
        }
    }
}
