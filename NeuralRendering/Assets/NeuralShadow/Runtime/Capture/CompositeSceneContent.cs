using System;
using UnityEngine;
namespace NeuralShadow.Capture
{
    public static class CompositeSceneContent
    {
        // 由采集帧编号驱动两次真实的运动与保持状态切换。
        public static float Progress(int frame,int profile)
        {
            // 在输入尺寸变化时重建推理中间资源。
            float Shape(float x)=>profile==0?x:profile==1?x*x*(3-2*x):x*x;
            if(frame>=23)return -.7f;
            if(frame<4)return 0;
            if(frame<12)return Shape((frame-3)/8f);
            if(frame<16)return 1;
            if(frame<24)return 1-1.7f*Shape((frame-15)/8f);
            return -.7f;
        }
        // 按场景种子和复杂度配置填充遮挡物与接收表面。
        public static void Populate(GameObject root,ShadowCaptureCase c,Camera view,Light sun,Material receiver,Material caster)
        {
            var rng=new System.Random(c.seed);
            // 从给定区间抽取随机数，使用当前场景的随机数状态。
            float R(float a,float b)=>a+(b-a)*(float)rng.NextDouble();
            // 创建场景部件，配置其局部变换、材质和接收表面层。
            GameObject Part(string name,PrimitiveType shape,Vector3 p,Vector3 scale,bool receive=false,float yaw=0)
            {
                var o=GameObject.CreatePrimitive(shape);o.name=name;o.layer=receive?27:28;o.transform.SetParent(root.transform,false);
                o.transform.localPosition=p;o.transform.localScale=scale;o.transform.localRotation=Quaternion.Euler(0,yaw,0);
                o.GetComponent<Renderer>().sharedMaterial=receive?receiver:caster;UnityEngine.Object.Destroy(o.GetComponent<Collider>());return o;
            }
            if(c.category!="skin")Part("Ground",PrimitiveType.Cube,new Vector3(0,-.15f,0),new Vector3(11,.3f,10),true);
            int n=8+c.tier*5;
            if(c.family==0){
                for(int i=0;i<n;i++){
                    float x=R(-3,3),z=R(-2.7f,2.7f),h=R(.4f,2.5f);
                    Part("LayerShelf",PrimitiveType.Cube,new Vector3(x,h,z),new Vector3(R(.6f,1.8f),.08f,R(.5f,1.4f)),true,R(-65,65));
                    Part("CrossCaster",PrimitiveType.Cube,new Vector3(x+R(-.4f,.4f),h+R(.12f,.8f),z),new Vector3(R(.035f,.22f),R(.25f,.9f),R(.8f,2)),false,R(-80,80));
                }
            }else if(c.family==1){
                for(int layer=0;layer<3;layer++)for(int i=0;i<6+c.tier*2;i++){
                    float gap=.38f+layer*.05f;
                    Part("Lattice",PrimitiveType.Cube,new Vector3((i-4)*gap,1+layer*.65f,layer*.7f-.7f),new Vector3(R(.025f,.11f),R(.6f,1.8f),.06f),false,layer*31);
                    Part("Crossbar",PrimitiveType.Cube,new Vector3(layer-.8f,.7f+i*.19f,layer*.7f-.7f),new Vector3(3.5f,.035f,.055f),false,layer*19);
                }
                for(int i=0;i<4;i++)Part("TiltReceiver",PrimitiveType.Cube,new Vector3(R(-2,2),R(.2f,.7f),R(-1.5f,1.5f)),new Vector3(1.7f,.1f,1.1f),true,R(-60,60));
            }else if(c.family==2){
                for(int i=0;i<n*2;i++){
                    float h=R(.15f,1.2f);var shape=i%3==0?PrimitiveType.Sphere:PrimitiveType.Cube;
                    Part("ContactCluster",shape,new Vector3(R(-2.6f,2.6f),h*.5f+R(.005f,.08f),R(-2,2)),new Vector3(R(.25f,1.4f),h,R(.3f,1.4f)),i%2==0,R(-90,90));
                }
            }else if(c.family==3){
                for(int i=0;i<5+c.tier;i++){
                    float z=-2.4f+i*.8f,h=R(1.5f,3.1f);
                    Part("BrokenWall",PrimitiveType.Cube,new Vector3(i%2==0?-2:2,h*.5f,z),new Vector3(.16f,h,R(.45f,1.1f)),true,R(-20,20));
                    Part("Bridge",PrimitiveType.Cube,new Vector3(R(-.6f,.6f),h,z),new Vector3(R(2.2f,4.5f),.12f,.35f),false,R(-35,35));
                    Part("Stair",PrimitiveType.Cube,new Vector3(-.9f+i*.28f,.12f*(i+1),z),new Vector3(1.4f,.24f*(i+1),.7f),true,R(-20,20));
                }
            }else if(c.family==4){
                for(int i=0;i<n;i++){
                    Part("CurvedReceiver",i%2==0?PrimitiveType.Sphere:PrimitiveType.Capsule,new Vector3(R(-2.5f,2.5f),R(.3f,1.1f),R(-2,2)),new Vector3(R(.5f,1.4f),R(.6f,1.5f),R(.6f,1.4f)),true,R(-80,80));
                    Part("SlantedOccluder",PrimitiveType.Cube,new Vector3(R(-2,2),R(1.7f,3),R(-2,2)),new Vector3(R(.04f,.18f),.7f,R(.6f,2)),false,R(-90,90));
                }
            }else{
                for(int i=0;i<10+c.tier*3;i++)Part("SkinLayerCaster",i%3==0?PrimitiveType.Cylinder:PrimitiveType.Cube,new Vector3(R(-2.2f,2.2f),R(1.8f,3.2f),R(-1.4f,1.4f)),new Vector3(R(.04f,.2f),R(.3f,.8f),R(.3f,1.3f)),false,R(-80,80));
            }
            if(c.category!="skin") {view.transform.position=new Vector3(-7.5f,6.8f,-8.8f);view.transform.LookAt(new Vector3(0,.8f,0));}
            view.fieldOfView=48;view.nearClipPlane=.1f;view.farClipPlane=100;
            sun.transform.rotation=Quaternion.Euler(c.elevation,c.azimuth,0);sun.shadows=LightShadows.Hard;Shader.SetGlobalFloat("_NSStudyRadiusDegrees",c.radius);
        }
    }
}
