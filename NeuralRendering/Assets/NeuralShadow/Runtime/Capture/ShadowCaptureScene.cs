using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
namespace NeuralShadow.Capture
{
    [Serializable] public sealed class ShadowCaptureCase
    {
        public int id,seed,family,tier,width=1920,height=1080,frames=120,start_frame=0,trajectory_frames=120;
        public int profile;public float light_amplitude=10;public int layout_id,content_version;public string mesh_resource;public int[] sample_frames;public string split,category,motion;public float radius=1.5f,elevation=45,azimuth=-30,speed=1,amplitude=.45f;
        // 将当前场景配置映射为基础布局参数。
        public CaptureLayout Layout()=>new CaptureLayout{id=id,seed=seed,family=family,tier=tier,width=width,height=height,split=split,category=category,radius=radius,elevation=elevation,azimuth=azimuth};
    }
    [Serializable] public sealed class ShadowCaptureManifest {public string scope;public ShadowCaptureCase[] cases;}
    public sealed class ShadowCaptureScene:MonoBehaviour
    {
        sealed class Pose {public Transform transform;public Vector3 position;public Quaternion rotation;public bool receiver;}
        readonly List<Pose> poses=new List<Pose>();Camera view;Light sun;ShadowCaptureCase c;Vector3 cameraInitial;Quaternion cameraRotation;Transform bone;Quaternion boneRotation;Mesh ownedMesh;readonly List<Transform> authoredBones=new List<Transform>();
        public Renderer[] Surfaces {get;private set;}
        // 按当前用例创建场景对象，并配置相机、光照与渲染资源。
        public static ShadowCaptureScene Create(ShadowCaptureCase c,Camera view,Light sun,Material receiver,Material caster)
        {
            var root=c.content_version>=11?new GameObject("Capture_"+c.id):CaptureLayoutBuilder.Create(c.Layout(),view,sun,receiver,caster);var state=root.AddComponent<ShadowCaptureScene>();state.view=view;state.sun=sun;state.c=c;view.farClipPlane=200;
            if(c.category=="skin"){if(string.IsNullOrEmpty(c.mesh_resource))state.MakeSkin(receiver,caster);else state.MakeAuthoredSkin(receiver,caster);}
            if(c.content_version==14)CompositeSceneContent.Populate(root,c,view,sun,receiver,caster);
            else if(c.content_version==12)HardSceneContent.Populate(root,c,view,sun,receiver,caster);
            else if(c.content_version==11)ExpandedSceneContent.Populate(root,c,view,sun,receiver,caster);
            state.cameraInitial=view.transform.position;state.cameraRotation=view.transform.rotation;
            state.Surfaces=root.GetComponentsInChildren<Renderer>();
            foreach(var r in state.Surfaces)if(r.name!="Ground")state.poses.Add(new Pose{transform=r.transform,position=r.transform.position,rotation=r.transform.rotation,receiver=r.gameObject.layer==27});
            return state;
        }
        // 创建实验用蒙皮网格及骨骼数据。
        void MakeSkin(Material receiver,Material caster)
        {
            foreach(Transform child in transform){child.gameObject.SetActive(false);Destroy(child.gameObject);}
            // 创建场景部件，配置其局部变换、材质和接收表面层。
            GameObject Part(string name,PrimitiveType type,Vector3 p,Vector3 scale,Material material,int layer){var o=GameObject.CreatePrimitive(type);o.name=name;o.transform.SetParent(transform);o.transform.position=p;o.transform.localScale=scale;o.layer=layer;o.GetComponent<Renderer>().sharedMaterial=material;Destroy(o.GetComponent<Collider>());return o;}
            Part("Ground",PrimitiveType.Cube,new Vector3(0,-.15f,0),new Vector3(8,.3f,7),receiver,27);
            var surface=new GameObject("SkinnedReceiver");surface.layer=27;surface.transform.SetParent(transform);surface.transform.position=new Vector3(0,1.1f,0);
            var b0=new GameObject("FixedBone").transform;b0.SetParent(surface.transform,false);bone=new GameObject("BendBone").transform;bone.SetParent(surface.transform,false);boneRotation=bone.localRotation;
            const int nx=33,nz=13;var vertices=new Vector3[nx*nz];var normals=new Vector3[vertices.Length];var uv=new Vector2[vertices.Length];var weights=new BoneWeight[vertices.Length];var triangles=new List<int>();
            for(int z=0;z<nz;z++)for(int x=0;x<nx;x++){int i=z*nx+x;float u=x/(float)(nx-1);vertices[i]=new Vector3((u-.5f)*4,0,(z/(float)(nz-1)-.5f)*2.6f);normals[i]=Vector3.up;uv[i]=new Vector2(u,z/(float)(nz-1));weights[i]=new BoneWeight{boneIndex0=0,weight0=1-u,boneIndex1=1,weight1=u};if(x<nx-1&&z<nz-1)triangles.AddRange(new[]{i,i+nx,i+1,i+1,i+nx,i+nx+1});}
            var mesh=new Mesh{name="V6 procedural skinned grid",vertices=vertices,normals=normals,uv=uv,triangles=triangles.ToArray(),boneWeights=weights,bindposes=new[]{b0.worldToLocalMatrix*surface.transform.localToWorldMatrix,bone.worldToLocalMatrix*surface.transform.localToWorldMatrix}};mesh.RecalculateBounds();
            var skin=surface.AddComponent<SkinnedMeshRenderer>();skin.sharedMesh=mesh;ownedMesh=mesh;skin.bones=new[]{b0,bone};skin.rootBone=b0;skin.updateWhenOffscreen=true;skin.localBounds=new Bounds(Vector3.zero,new Vector3(8,5,7));skin.sharedMaterial=receiver;
            for(int i=0;i<4;i++)Part("SkinCaster",PrimitiveType.Cube,new Vector3(-1.4f+i*.9f,2.3f,.3f),new Vector3(.12f,.75f,.6f),caster,28);
            view.transform.position=new Vector3(-5,5,-6);view.transform.LookAt(new Vector3(0,1,0));
        }
        [Serializable] sealed class SkinWeight {public int a,b;public float wa,wb;}
        [Serializable] sealed class SkinData {public string name;public Vector3[] vertices,normals,bone_centres;public int[] triangles;public SkinWeight[] weights;}
        // 载入或构造指定的蒙皮资产，用于场景运动验证。
        void MakeAuthoredSkin(Material receiver,Material caster)
        {
            foreach(Transform child in transform){child.gameObject.SetActive(false);Destroy(child.gameObject);}
            // 创建场景部件，配置其局部变换、材质和接收表面层。
            GameObject Part(string name,Vector3 p,Vector3 scale,Material material,int layer){var o=GameObject.CreatePrimitive(PrimitiveType.Cube);o.name=name;o.transform.SetParent(transform);o.transform.position=p;o.transform.localScale=scale;o.layer=layer;o.GetComponent<Renderer>().sharedMaterial=material;Destroy(o.GetComponent<Collider>());return o;}
            Part("Ground",new Vector3(0,-.15f,0),new Vector3(8,.3f,7),receiver,27);
            var asset=Resources.Load<TextAsset>(c.mesh_resource);if(asset==null)throw new InvalidOperationException("Missing authored skin "+c.mesh_resource);var data=JsonUtility.FromJson<SkinData>(asset.text);
            var surface=new GameObject(data.name);surface.layer=27;surface.transform.SetParent(transform);surface.transform.position=new Vector3(0,1.1f,0);
            for(int k=0;k<data.bone_centres.Length;k++){var b=new GameObject("Bone"+k).transform;b.SetParent(surface.transform,false);b.localPosition=data.bone_centres[k];authoredBones.Add(b);}
            var mesh=new Mesh{name=data.name,vertices=data.vertices,normals=data.normals,triangles=data.triangles,boneWeights=data.weights.Select(w=>new BoneWeight{boneIndex0=w.a,weight0=w.wa,boneIndex1=w.b,weight1=w.wb}).ToArray(),bindposes=authoredBones.Select(b=>b.worldToLocalMatrix*surface.transform.localToWorldMatrix).ToArray()};mesh.RecalculateBounds();ownedMesh=mesh;
            var skin=surface.AddComponent<SkinnedMeshRenderer>();skin.sharedMesh=mesh;skin.bones=authoredBones.ToArray();skin.rootBone=authoredBones[0];skin.updateWhenOffscreen=true;skin.localBounds=new Bounds(Vector3.zero,new Vector3(9,6,8));skin.sharedMaterial=receiver;
            var rng=new System.Random(c.seed);for(int i=0;i<4;i++)Part("SkinCaster",new Vector3(-1.4f+i*.9f,2.3f,.15f+(float)rng.NextDouble()*.3f),new Vector3(.07f+(float)rng.NextDouble()*.10f,.75f,.6f),caster,28);
            view.transform.position=new Vector3(-5,5,-6);view.transform.LookAt(new Vector3(0,1,0));
        }
        // 在组件销毁时释放持有的资源，并清理相关回调或状态。
        void OnDestroy(){if(ownedMesh!=null)Destroy(ownedMesh);}
        // 按指定帧更新场景姿态与光照，使运动可由帧编号重现。
        public void Apply(int frame)
        {
            if(c.content_version==14){ApplyCompositeMotion(frame);return;}
            if(c.content_version==12){ApplyHardMotion(frame);return;}
            if(c.content_version==11){ApplyExpandedMotion(frame);return;}
            float t=frame/30f*c.speed,a=c.amplitude,s=Mathf.Sin(t*1.7f),q=Mathf.Sin(t*1.1f);bool move=c.motion=="translate"||c.motion=="both"||c.motion=="camera_receiver"||c.motion=="reveal_cut";
            foreach(var p in poses){p.transform.position=p.position;p.transform.rotation=p.rotation;if(p.receiver&&move)p.transform.position+=new Vector3(a*s,.08f*q,a*.55f*q);if(p.receiver&&c.motion=="rotate")p.transform.rotation=Quaternion.Euler(12*s,22*q,0)*p.rotation;if(!p.receiver&&c.motion=="both")p.transform.position+=new Vector3(-a*.6f*s,0,a*q);}
            if(bone!=null)bone.localRotation=boneRotation*Quaternion.Euler(0,0,25*s);
            for(int k=0;k<authoredBones.Count;k++)authoredBones[k].localRotation=Quaternion.Euler(0,0,(14+3*k)*Mathf.Sin(t*(1.2f+.12f*k)+k*.6f));
            view.transform.SetPositionAndRotation(cameraInitial,cameraRotation);
            if(c.motion=="camera_receiver"||c.motion=="skin_camera"){view.transform.position+=new Vector3(a*q,.12f*s,0);view.transform.LookAt(c.category=="skin"?new Vector3(0,1,0):new Vector3(0,c.family==1?.8f:.35f,0));}
            if(c.motion=="reveal_cut"&&frame>=c.trajectory_frames/2){view.transform.position+=new Vector3(-2,1,.5f);view.transform.LookAt(new Vector3(0,.6f,0));}
        }
        // 按帧号更新扩展场景的相机、物体及骨骼运动，保持阶段复用固定姿态。
        void ApplyCompositeMotion(int frame)
        {
            float u=CompositeSceneContent.Progress(frame,c.profile),a=c.amplitude;
            // 所有变换均由采集帧编号决定，因此保持阶段能够精确静止。
            for(int i=0;i<poses.Count;i++){
                var p=poses[i];float phase=.37f*i;
                float q=Mathf.Sin(u*c.speed*(1.1f+.03f*(i%5))+phase)-Mathf.Sin(phase);
                p.transform.SetPositionAndRotation(p.position,p.rotation);
                if(p.receiver){p.transform.position+=new Vector3(.18f*a*q,.06f*a*u,-.12f*a*q);p.transform.rotation=Quaternion.Euler(4*u,8*q,2*u)*p.rotation;}
                else{p.transform.position+=new Vector3(-.7f*a*q,.1f*a*u,.4f*a*u);p.transform.rotation=Quaternion.Euler(3*q,-22*u,8*q)*p.rotation;}
            }
            for(int k=0;k<authoredBones.Count;k++){
                float bend=Mathf.Sin(u*c.speed*(1.2f+.17f*k)+.5f*k)-Mathf.Sin(.5f*k);
                authoredBones[k].localRotation=Quaternion.Euler(7*u,5*bend,(15+4*k)*bend);
            }
            view.transform.SetPositionAndRotation(cameraInitial+new Vector3(.5f*a*u,.12f*a*u,-.3f*a*u*u),cameraRotation*Quaternion.Euler(1.5f*u,4*u,0));
            sun.transform.rotation=Quaternion.Euler(c.elevation+c.light_amplitude*.4f*u,c.azimuth+c.light_amplitude*u,0);
        }
void ApplyExpandedMotion(int frame)
        {
            float u=ExpandedSceneContent.Progress(frame),a=c.amplitude;
            foreach(var p in poses){
                p.transform.SetPositionAndRotation(p.position,p.rotation);
                if(p.receiver){p.transform.position+=new Vector3(.32f*a*u,.05f*a*u,-.18f*a*u);p.transform.rotation=Quaternion.Euler(5*u,12*u,0)*p.rotation;}
                else{p.transform.position+=new Vector3(-a*u,.12f*a*u,.55f*a*u);p.transform.rotation=Quaternion.Euler(0,-18*u,7*u)*p.rotation;}
            }
            for(int k=0;k<authoredBones.Count;k++)authoredBones[k].localRotation=Quaternion.Euler(5*u,0,(12+4*k)*u);
            view.transform.SetPositionAndRotation(cameraInitial+new Vector3(.65f*a*u,.15f*a*u,-.25f*a*u),cameraRotation*Quaternion.Euler(0,3*u,0));
        }
void ApplyHardMotion(int frame)
        {
            float u=HardSceneContent.Progress(frame),a=c.amplitude;
            bool camera=c.motion=="camera_only",caster=c.motion=="caster_only",receiver=c.motion=="receiver_only",deform=c.motion=="deform_only";
            foreach(var p in poses){
                p.transform.SetPositionAndRotation(p.position,p.rotation);
                if(p.receiver&&receiver){p.transform.position+=new Vector3(.32f*a*u,.05f*a*u,-.18f*a*u);p.transform.rotation=Quaternion.Euler(5*u,12*u,0)*p.rotation;}
                else if(!p.receiver&&caster){p.transform.position+=new Vector3(-a*u,.12f*a*u,.55f*a*u);p.transform.rotation=Quaternion.Euler(0,-18*u,7*u)*p.rotation;}
            }
            for(int k=0;k<authoredBones.Count;k++)authoredBones[k].localRotation=deform?Quaternion.Euler(5*u,0,(12+4*k)*u):Quaternion.identity;
            view.transform.SetPositionAndRotation(cameraInitial+(camera?new Vector3(.65f*a*u,.15f*a*u,-.25f*a*u):Vector3.zero),cameraRotation*(camera?Quaternion.Euler(0,3*u,0):Quaternion.identity));
        }
    }
}
