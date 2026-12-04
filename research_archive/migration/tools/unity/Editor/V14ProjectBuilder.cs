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
        static T Asset<T>(string path) where T:UnityEngine.Object => AssetDatabase.LoadAssetAtPath<T>(path);
        static UniversalRenderPipelineAsset Pipeline(string name,ScriptableRendererFeature feature)
        {
            Directory.CreateDirectory(Folder);AssetDatabase.Refresh();
            string rendererPath=Folder+"/"+name+"Renderer.asset";
            var renderer=Asset<UniversalRendererData>(rendererPath);
            if(renderer==null){renderer=ScriptableObject.CreateInstance<UniversalRendererData>();AssetDatabase.CreateAsset(renderer,rendererPath);}
            foreach(var old in renderer.rendererFeatures)if(old!=null)UnityEngine.Object.DestroyImmediate(old,true);
            renderer.rendererFeatures.Clear();feature.name=name;AssetDatabase.AddObjectToAsset(feature,renderer);renderer.rendererFeatures.Add(feature);EditorUtility.SetDirty(renderer);
            string pipelinePath=Folder+"/"+name+"Pipeline.asset";
            var pipeline=Asset<UniversalRenderPipelineAsset>(pipelinePath);
            if(pipeline==null){pipeline=UniversalRenderPipelineAsset.Create(renderer);AssetDatabase.CreateAsset(pipeline,pipelinePath);}
            pipeline.shadowCascadeCount=4;pipeline.mainLightShadowmapResolution=2048;pipeline.shadowDistance=100;
            pipeline.supportsCameraDepthTexture=true;pipeline.msaaSampleCount=1;pipeline.renderScale=1;
            GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
            EditorUtility.SetDirty(pipeline);AssetDatabase.SaveAssets();return pipeline;
        }
        static Camera CameraAndLight(out Light sun)
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var view=new GameObject("Main Camera").AddComponent<Camera>();view.tag="MainCamera";
            view.gameObject.AddComponent<UniversalAdditionalCameraData>();view.nearClipPlane=.1f;view.farClipPlane=200;
            sun=new GameObject("Directional Light").AddComponent<Light>();sun.type=LightType.Directional;sun.shadows=LightShadows.Hard;sun.intensity=1;
            sun.transform.rotation=Quaternion.Euler(45,-30,0);RenderSettings.sun=sun;RenderSettings.ambientLight=Color.gray;
            return view;
        }
        static void Build(string scene,string directory,string executable)
        {
            if(Directory.Exists(directory))throw new IOException("Choose a new build directory: "+directory);
            Directory.CreateDirectory(directory);PlayerSettings.runInBackground=true;PlayerSettings.enableFrameTimingStats=true;
            var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions{scenes=new[]{scene},locationPathName=Path.Combine(directory,executable),target=BuildTarget.StandaloneWindows64,options=BuildOptions.Development});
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
                if(shader==null)throw new InvalidOperationException("Capture shader is missing");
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
                settings.spatialNetwork=Asset<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/SparseV3Network.compute");
                settings.fusionNetwork=Asset<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14Compact.compute");
                AssetDatabase.CreateAsset(settings,Folder+"/V14Settings.asset");
                var feature=ScriptableObject.CreateInstance<NeuralShadowRendererFeature>();feature.settings=settings;
                Pipeline("V14Demo",feature);var view=CameraAndLight(out var sun);
                var material=new Material(Shader.Find("Neural Shadow/V14 Lit"));AssetDatabase.CreateAsset(material,Folder+"/V14Material.mat");
                var demo=view.gameObject.AddComponent<V14DemoController>();demo.sun=sun;demo.receiver=material;demo.caster=material;demo.settings=settings;
                demo.manifest=Asset<TextAsset>("Assets/NeuralShadow/Models/demo_manifest.json");
                string scene=Folder+"/V14Demo.unity";EditorSceneManager.SaveScene(EditorSceneManager.GetActiveScene(),scene);AssetDatabase.SaveAssets();
                EditorBuildSettings.scenes=new[]{new EditorBuildSettingsScene(scene,true)};
                Build(scene,Path.GetFullPath(CaptureArguments.Arg("-demoBuildDirectory")),"NeuralShadowV14.exe");EditorApplication.Exit(0);
            }catch(Exception e){Debug.LogException(e);EditorApplication.Exit(1);}
        }
    }
}
