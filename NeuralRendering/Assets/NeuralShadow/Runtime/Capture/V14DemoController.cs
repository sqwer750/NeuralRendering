using System;
using System.Collections;
using System.IO;
using UnityEngine;
using NeuralShadow.V14;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
namespace NeuralShadow.Capture
{
    public sealed class V14DemoController : MonoBehaviour
    {
        public TextAsset manifest;
        public Material receiver,caster;
        public Light sun;
        public NeuralShadowSettings settings;
        public NeuralShadowRendererFeature feature;
        public UniversalRenderPipelineAsset pipeline;
        public TextAsset independentManifest;
        public GameObject[] independentModels;
        IndependentAssetManifest independentProtocol;
        IndependentAssetScene independent;
        bool assetMode;
        ShadowCaptureScene geometry;
        float started;
        int scenario;
        ShadowCaptureCase[] cases;
        void Start()
        {
            if(CaptureArguments.Arg("-assetCapture")!=null||CaptureArguments.Arg("-assetPresented")!=null){enabled=false;return;}
            GraphicsSettings.defaultRenderPipeline=pipeline;QualitySettings.renderPipeline=pipeline;
            cases=JsonUtility.FromJson<ShadowCaptureManifest>(manifest.text).cases;
            independentProtocol=JsonUtility.FromJson<IndependentAssetManifest>(independentManifest.text);
            assetMode=CaptureArguments.Arg("-demoAssets")!=null;
            CreateScenario();
            var control=gameObject.AddComponent<NeuralShadowControl>();control.settings=settings;control.showSwitch=true;
            string screenshot=CaptureArguments.Arg("-demoScreenshot");
            if(screenshot!=null)StartCoroutine(CaptureValidation(screenshot));
        }
        void CreateScenario()
        {
            if(geometry!=null){geometry.gameObject.SetActive(false);Destroy(geometry.gameObject);}
            geometry=null;independent?.Dispose();independent=null;
            if(assetMode){var spec=independentProtocol.cases[scenario];independent=new IndependentAssetScene(spec,independentModels[spec.asset],receiver,GetComponent<Camera>(),sun);settings.lightRadiusDegrees=spec.radius;}
            else{geometry=ShadowCaptureScene.Create(cases[scenario],GetComponent<Camera>(),sun,receiver,caster);settings.lightRadiusDegrees=cases[scenario].radius;}
            Shader.SetGlobalInt("_NSStudyDebug",0);settings.ResetHistory();
            NeuralShadowReceiverRegistry.Refresh();started=Time.time;
        }
        void Update(){if(geometry!=null)geometry.Apply((int)((Time.time-started)*30)%cases[scenario].trajectory_frames);if(independent!=null)independent.Apply(((Time.time-started)*30)%independentProtocol.dynamic_frames);}
        IEnumerator CaptureValidation(string path)
        {
            for(int i=0;i<45;i++)yield return new WaitForEndOfFrame();
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path)));
            var view=GetComponent<Camera>();
            var target=new RenderTexture(1280,720,24,RenderTextureFormat.ARGB32);target.Create();view.targetTexture=target;
            for(int i=0;i<4;i++){yield return null;view.Render();}
            var image=new Texture2D(target.width,target.height,TextureFormat.RGB24,false);
            var prior=RenderTexture.active;RenderTexture.active=target;
            image.ReadPixels(new Rect(0,0,target.width,target.height),0,0);image.Apply();File.WriteAllBytes(path,image.EncodeToPNG());
            RenderTexture.active=prior;view.targetTexture=null;target.Release();Destroy(target);Destroy(image);
            bool passed=File.Exists(path)&&feature.ScheduledFrames>0;
            File.WriteAllText(path+".json","{\"passed\":"+(passed?"true":"false")+",\"scheduled_frames\":"+feature.ScheduledFrames+",\"allocated_bytes\":"+feature.AllocatedBytes+",\"status\":\""+NeuralShadowRendererFeature.LastStatus+"\"}");
            Application.Quit(passed?0:1);
        }
        void OnGUI()
        {
            GUILayout.BeginArea(new Rect(10,80,380,100),GUI.skin.box);
            GUILayout.Label("V14 small / frozen V3 backbone");
            GUILayout.Label("Space: next scene. Existing stop/static limitations retained.");
            if(GUILayout.Button(assetMode?"Show composite cases":"Show independent assets")){assetMode=!assetMode;scenario=0;CreateScenario();}
            GUILayout.EndArea();
            if(Event.current.type==EventType.KeyDown&&Event.current.keyCode==KeyCode.Space){scenario=(scenario+1)%(assetMode?independentProtocol.cases.Length:cases.Length);CreateScenario();}
        }
    }
}
