using System;
using UnityEngine;
using NeuralShadow.V14;
namespace NeuralShadow.Capture
{
    public sealed class V14DemoController : MonoBehaviour
    {
        public TextAsset manifest;
        public Material receiver,caster;
        public Light sun;
        public NeuralShadowSettings settings;
        ShadowCaptureScene geometry;
        float started;
        int scenario;
        ShadowCaptureCase[] cases;
        void Start()
        {
            cases=JsonUtility.FromJson<ShadowCaptureManifest>(manifest.text).cases;
            CreateScenario();
            var control=gameObject.AddComponent<NeuralShadowControl>();control.settings=settings;control.showSwitch=true;
        }
        void CreateScenario()
        {
            if(geometry!=null){geometry.gameObject.SetActive(false);Destroy(geometry.gameObject);}
            geometry=ShadowCaptureScene.Create(cases[scenario],GetComponent<Camera>(),sun,receiver,caster);
            Shader.SetGlobalInt("_NSStudyDebug",0);settings.ResetHistory();
            NeuralShadowReceiverRegistry.Refresh();started=Time.time;
        }
        void Update(){if(geometry!=null)geometry.Apply((int)((Time.time-started)*30)%cases[scenario].trajectory_frames);}
        void OnGUI()
        {
            GUILayout.BeginArea(new Rect(10,80,380,100),GUI.skin.box);
            GUILayout.Label("V14 small / frozen V3 backbone");
            GUILayout.Label("Space: next scene. Existing stop/static limitations retained.");
            GUILayout.EndArea();
            if(Event.current.type==EventType.KeyDown&&Event.current.keyCode==KeyCode.Space){scenario=(scenario+1)%cases.Length;CreateScenario();}
        }
    }
}
