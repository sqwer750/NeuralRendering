using System;
using System.Linq;
using UnityEngine;
namespace NeuralShadow.Capture
{
    [Serializable] public sealed class IndependentAssetCase
    {
        public int id,asset;public string name;public float length,yaw,elevation,azimuth,radius;
    }
    [Serializable] public sealed class IndependentAssetManifest
    {
        public int dynamic_frames,dynamic_width,dynamic_height,static_width,static_height,teacher_start,teacher_max;
        public float teacher_receiver_mse_max,teacher_edge_mse_max;
        public float presentation_warm_seconds,presentation_measure_seconds;
        public IndependentAssetCase[] cases;
    }
    // Owns the rigid-asset framing and motion used by the selected model's independent scene review.
    public sealed class IndependentAssetScene:IDisposable
    {
        readonly GameObject root;readonly Transform pivot;readonly Camera view;readonly Light sun;
        readonly IndependentAssetCase spec;readonly Vector3 cameraStart;readonly Quaternion cameraRotation;
        public Renderer[] Surfaces {get;private set;}
        public IndependentAssetScene(IndependentAssetCase spec,GameObject prefab,Material receiver,Camera view,Light sun)
        {
            this.spec=spec;this.view=view;this.sun=sun;
            root=new GameObject("Independent_"+spec.name);pivot=new GameObject("Asset motion").transform;pivot.SetParent(root.transform,false);
            var model=UnityEngine.Object.Instantiate(prefab,pivot);model.transform.localRotation=Quaternion.Euler(0,spec.yaw,0)*model.transform.localRotation;
            var renderers=model.GetComponentsInChildren<Renderer>();
            if(renderers.Length==0||renderers.Any(r=>r is SkinnedMeshRenderer))throw new InvalidOperationException("Independent review requires a nonempty rigid imported mesh");
            Bounds bounds=renderers[0].bounds;foreach(var r in renderers)bounds.Encapsulate(r.bounds);
            model.transform.localScale*=spec.length/Mathf.Max(bounds.size.x,Mathf.Max(bounds.size.y,bounds.size.z));
            bounds=renderers[0].bounds;foreach(var r in renderers)bounds.Encapsulate(r.bounds);
            model.transform.position-=new Vector3(bounds.center.x,bounds.min.y,bounds.center.z);
            foreach(var r in renderers){r.gameObject.layer=27;r.sharedMaterials=Enumerable.Repeat(receiver,r.sharedMaterials.Length).ToArray();r.shadowCastingMode=UnityEngine.Rendering.ShadowCastingMode.On;r.receiveShadows=true;}
            var ground=GameObject.CreatePrimitive(PrimitiveType.Cube);ground.name="Ground";ground.transform.SetParent(root.transform,false);
            ground.transform.position=new Vector3(0,-.04f,0);ground.transform.localScale=new Vector3(spec.length*8,.08f,spec.length*8);ground.layer=27;ground.GetComponent<Renderer>().sharedMaterial=receiver;UnityEngine.Object.Destroy(ground.GetComponent<Collider>());
            Surfaces=new[]{ground.GetComponent<Renderer>()}.Concat(renderers).ToArray();
            float height=bounds.size.y,shadowLength=height/Mathf.Tan((spec.elevation-spec.radius)*Mathf.Deg2Rad);
            Vector3 focus=new Vector3(0,height*.25f,0)+(Quaternion.Euler(0,spec.azimuth,0)*Vector3.forward)*(shadowLength*.45f);
            cameraStart=focus+new Vector3(-1.25f,1.1f,-1.45f).normalized*(spec.length*2.4f+shadowLength*.7f);
            cameraRotation=Quaternion.LookRotation(focus-cameraStart,Vector3.up);view.nearClipPlane=.03f;view.farClipPlane=40;view.fieldOfView=42;Apply(0);
        }
        public void Apply(float frame)
        {
            int low=Mathf.FloorToInt(frame);float u=Mathf.Lerp(CompositeSceneContent.Progress(low,1),CompositeSceneContent.Progress(low+1,1),frame-low);
            pivot.SetPositionAndRotation(new Vector3(.12f*spec.length*u,0,.05f*spec.length*u),Quaternion.Euler(0,18*u,0));
            view.transform.SetPositionAndRotation(cameraStart+new Vector3(.12f*spec.length*u,.04f*spec.length*u,0),cameraRotation*Quaternion.Euler(0,3*u,0));
            sun.transform.rotation=Quaternion.Euler(spec.elevation+2*u,spec.azimuth+8*u,0);
        }
        public void Dispose(){if(root!=null){root.SetActive(false);UnityEngine.Object.Destroy(root);}}
    }
}
