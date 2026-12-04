using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace NeuralShadow.V14
{
    // 每个表面的标识保持稳定，不随变换或细节层级变化；无需回读网格或替换材质。
    public static class NeuralShadowReceiverRegistry
    {
        static readonly Dictionary<Object,int> ids=new();
        static int nextId=1;
        static readonly List<Renderer> waterReceivers=new();
        static readonly int Property=Shader.PropertyToID("_NSV14ObjectId");
        // 清空接收表面标识与水面登记状态，并重新安装场景加载回调。
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void Reset(){ids.Clear();waterReceivers.Clear();nextId=1;SceneManager.sceneLoaded-=Loaded;SceneManager.sceneLoaded+=Loaded;}
        // 在场景加载完成后刷新接收表面登记。
        static void Loaded(Scene scene,LoadSceneMode mode)=>Refresh();
        // 取得对象的稳定登记标识，首次遇到时分配新编号。
        static int Id(Object value){if(!ids.TryGetValue(value,out int id)){id=nextId++;ids.Add(value,id);}return id;}
        // 扫描支持神经阴影的渲染对象，为表面写入标识并登记水面接收对象。
        public static void Refresh()
        {
            waterReceivers.Clear();
            var block=new MaterialPropertyBlock();
            foreach(var r in Object.FindObjectsByType<Renderer>())
            {
                bool supported=false;foreach(var m in r.sharedMaterials)if(m!=null&&m.FindPass("NSV14 Native")>=0){supported=true;if(m.shader.FindPassTagValue(m.FindPass("NSV14 Native"),new UnityEngine.Rendering.ShaderTagId("LightMode")).name=="NSV14WaterNative")waterReceivers.Add(r);break;}
                if(!supported)continue;r.GetPropertyBlock(block);block.SetFloat(Property,Id(r));r.SetPropertyBlock(block);block.Clear();
            }
            foreach(var t in Terrain.activeTerrains){t.GetSplatMaterialPropertyBlock(block);block.SetFloat(Property,Id(t));t.SetSplatMaterialPropertyBlock(block);block.Clear();}
        }
        // 为水面准备神经阴影所需的渲染或历史状态。
        public static bool PrepareWater(Camera camera)
        {
            bool visible=false;var planes=GeometryUtility.CalculateFrustumPlanes(camera);var block=new MaterialPropertyBlock();
            foreach(var r in waterReceivers)if(r!=null&&r.enabled&&r.gameObject.activeInHierarchy&&(camera.cullingMask&(1<<r.gameObject.layer))!=0&&GeometryUtility.TestPlanesAABB(planes,r.bounds))
            {r.GetPropertyBlock(block);block.SetFloat(Property,Id(r));r.SetPropertyBlock(block);block.Clear();visible=true;}
            return visible;
        }
    }
}
