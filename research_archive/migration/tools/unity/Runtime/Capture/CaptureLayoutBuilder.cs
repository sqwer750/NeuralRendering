using System;
using UnityEngine;
namespace NeuralShadow.Capture
{
    [Serializable] public sealed class CaptureLayout
    {
        public int id,seed,family,tier,width=1920,height=1080;public string split,category;
        public float radius=1.5f,elevation=45,azimuth=-30;
    }
    [Serializable] public sealed class CaptureLayoutManifest {public string scope;public CaptureLayout[] cases;}
    public static class CaptureLayoutBuilder
    {
        // 按当前用例创建场景对象，并配置相机、光照与渲染资源。
        public static GameObject Create(CaptureLayout c,Camera view,Light sun,Material receiver,Material caster)
        {
            var root=new GameObject("V4_"+c.id);var rng=new System.Random(c.seed);
            // 从给定区间抽取随机数，使用当前场景的随机数状态。
            float R(float a,float b)=>a+(b-a)*(float)rng.NextDouble();
            // 创建场景部件，配置其局部变换、材质和接收表面层。
            GameObject Part(string name,PrimitiveType shape,Vector3 p,Vector3 scale,bool receive=false)
            {
                var o=GameObject.CreatePrimitive(shape);o.name=name;o.layer=receive?27:28;o.transform.SetParent(root.transform,false);o.transform.localPosition=p;o.transform.localScale=scale;
                o.GetComponent<Renderer>().sharedMaterial=receive?receiver:caster;UnityEngine.Object.Destroy(o.GetComponent<Collider>());return o;
            }
            int count=new[]{8,32,96}[c.tier],side=Mathf.CeilToInt(Mathf.Sqrt(count));float spacing=c.family==1?3.8f:3.0f,extent=side*spacing;
            Part("Ground",PrimitiveType.Cube,new Vector3(0,-.15f,0),new Vector3(extent+5,.3f,extent+5),true);
            for(int i=0;i<count;i++)
            {
                float x=(i%side-(side-1)*.5f)*spacing+R(-.15f,.15f),z=(i/side-(side-1)*.5f)*spacing+R(-.15f,.15f);
                if(c.family==0)
                {
                    float h=R(.85f,1.15f),leg=R(.035f,.095f);
                    Part("TableTop_"+i,PrimitiveType.Cube,new Vector3(x,h,z),new Vector3(1.5f,.12f,1.1f),true);
                    foreach(float a in new[]{-.6f,.6f})foreach(float b in new[]{-.4f,.4f})Part("TableLeg",PrimitiveType.Cube,new Vector3(x+a,h*.5f,z+b),new Vector3(leg,h,leg));
                    Part("ChairSeat",PrimitiveType.Cube,new Vector3(x+.9f,.45f,z+.15f),new Vector3(.55f,.08f,.55f),true);
                    Part("ChairBack",PrimitiveType.Cube,new Vector3(x+1.15f,.85f,z+.15f),new Vector3(.06f,.85f,.55f));
                    Part("Mug",PrimitiveType.Cylinder,new Vector3(x+.2f,h+.2f,z),new Vector3(.18f,.13f,.18f));
                }
                else if(c.family==1)
                {
                    float h=R(1.7f,3.6f);
                    Part("Facade",PrimitiveType.Cube,new Vector3(x,h*.5f,z+.65f),new Vector3(2.2f,h,.2f),true);
                    Part("CornerWall",PrimitiveType.Cube,new Vector3(x-.95f,h*.5f,z),new Vector3(.2f,h,1.4f),true);
                    Part("Awning",PrimitiveType.Cube,new Vector3(x,h*.7f,z-.1f),new Vector3(2.0f,.08f,1.35f));
                    for(int k=0;k<6;k++)Part("Railing",PrimitiveType.Cylinder,new Vector3(x-.75f+k*.3f,.55f,z-.85f),new Vector3(R(.025f,.06f),.55f,.04f));
                    Part("Handrail",PrimitiveType.Cube,new Vector3(x,1.1f,z-.85f),new Vector3(1.7f,.04f,.05f));
                }
                else
                {
                    for(int k=0;k<4;k++)Part("Step",PrimitiveType.Cube,new Vector3(x-.55f+k*.36f,(k+1)*.14f,z),new Vector3(.36f,(k+1)*.28f,1.25f),true);
                    Part("CurvedReceiver",PrimitiveType.Sphere,new Vector3(x+.9f,.32f,z),new Vector3(.8f,.65f,1.2f),true);
                    for(int k=0;k<4;k++)Part("ThinPole",PrimitiveType.Cylinder,new Vector3(x-.5f+k*.35f,.85f,z-.8f),new Vector3(R(.02f,.07f),.85f,.045f));
                }
            }
            float range=extent*.72f+3.5f;view.transform.position=new Vector3(-range,range*.72f,-range*.9f);view.transform.LookAt(new Vector3(0,c.family==1?.8f:.35f,0));view.fieldOfView=48;view.nearClipPlane=.1f;view.farClipPlane=100;
            sun.transform.rotation=Quaternion.Euler(c.elevation,c.azimuth,0);sun.shadows=LightShadows.Hard;Shader.SetGlobalFloat("_NSStudyRadiusDegrees",c.radius);return root;
        }
    }
}
