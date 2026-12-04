using System;
using System.Collections.Generic;
using NeuralShadow.V14;

using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace NeuralShadow.Capture
{
    public sealed class BackboneCaptureRendererFeature:ScriptableRendererFeature
    {
        public UnityEngine.Object model;public TextAsset contract;public ComputeShader fusedNetwork;public bool halfPrecisionCompute;
        readonly List<Camera> stale=new List<Camera>();
        readonly Dictionary<Camera,State> states=new Dictionary<Camera,State>();Pass pass;Reset reset;
        [Serializable] sealed class SemanticContract {public int schema_version;}
        // 返回当前保存的相机状态数量。
        public int ActiveCameraStates=>states.Count;
        public long AllocatedTextureBytes {get{long bytes=0;foreach(var state in states.Values)bytes+=(state.result!=null?36L:32L)*state.width*state.height+(state.compute?.Bytes??0);return bytes;}}
        public static int ScheduledFrames {get;private set;}public static string LastFailure {get;private set;}
        // 创建并配置渲染通道，指定其在 URP 流程中的执行时机。
        public override void Create(){RenderPipelineManager.beginCameraRendering-=BeforeCamera;RenderPipelineManager.beginCameraRendering+=BeforeCamera;DisposeStates();pass=new Pass(this){renderPassEvent=(RenderPassEvent)((int)RenderPassEvent.BeforeRenderingOpaques-1)};reset=new Reset{renderPassEvent=RenderPassEvent.BeforeRendering};}
        // 根据当前相机与功能开关，将所需阴影通道加入 URP 渲染队列。
        public override void AddRenderPasses(ScriptableRenderer renderer,ref RenderingData data)
        {
            stale.Clear();foreach(var item in states)
            {
                var c=item.Value.camera;var settings=c!=null?c.GetComponent<BackboneCaptureCamera>():null;
                if(c==null||!c.gameObject.activeInHierarchy||settings==null||!settings.isActiveAndEnabled||!settings.enableNeural||model==null||contract==null)stale.Add(item.Key);
            }
            foreach(var key in stale){states[key].Dispose();states.Remove(key);}
            renderer.EnqueuePass(reset);var camera=data.cameraData.camera;var opt=camera.GetComponent<BackboneCaptureCamera>();
            bool eligible=camera.cameraType==CameraType.Game&&data.cameraData.renderType==CameraRenderType.Base&&!camera.stereoEnabled&&opt!=null&&opt.isActiveAndEnabled&&opt.enableNeural&&model!=null&&contract!=null;
            if(eligible)renderer.EnqueuePass(pass);else if(states.TryGetValue(camera,out var unused)){unused.Dispose();states.Remove(camera);}
        }
        // 尝试取得当前采集纹理；资源尚未就绪时返回失败。
        public bool TryGetCaptureTextures(Camera camera,out RenderTexture spatial,out RenderTexture auxiliary,out RenderTexture result)
        {
            spatial=null;auxiliary=null;result=null;
            if(!states.TryGetValue(camera,out var state))return false;
            spatial=state.spatial.rt;auxiliary=state.aux.rt;result=state.result!=null?state.result.rt:state.spatial.rt;return true;
        }
        // 在目标相机渲染前准备本帧的实验状态。
        void BeforeCamera(ScriptableRenderContext context,Camera camera){if(!isActive){DisposeStates();Shader.SetGlobalFloat("_SparseShadowActive",0);Shader.SetGlobalFloat("_SparseRawBlocker",0);}}
        // 逐个释放相机状态及其历史资源，并清空状态集合。
        void DisposeStates(){foreach(var s in states.Values)s.Dispose();states.Clear();}
        // 释放本对象持有的渲染、推理或临时资源。
        protected override void Dispose(bool disposing){RenderPipelineManager.beginCameraRendering-=BeforeCamera;DisposeStates();Shader.SetGlobalFloat("_SparseShadowActive",0);}
        sealed class State:IDisposable
        {
            public Camera camera;public UnityEngine.Object model;public TextAsset contract;public ComputeShader kernel;public string contractText;public bool rawBlocker;public int width,height;public RTHandle spatial,aux,result;public FrozenSpatialInference compute;public bool fused,halfPrecision,bypass;
            // 初始化 State，保存构造参数及后续操作所需的状态。
            public State(Camera c,UnityEngine.Object m,TextAsset contract,int w,int h,ComputeShader specialized,bool useCompute,bool useHalfPrecision,bool bypassNetwork)
            {
                camera=c;model=m;this.contract=contract;contractText=contract.text;kernel=specialized;rawBlocker=JsonUtility.FromJson<SemanticContract>(contractText).schema_version==3;
                if(w<1||h<1||w>4096||h>4096)throw new ArgumentOutOfRangeException("Sparse inference size");
                width=w;height=h;fused=useCompute;halfPrecision=useHalfPrecision;bypass=bypassNetwork;
                try
                {
                    if(!bypass)compute=new FrozenSpatialInference(specialized,useHalfPrecision);
                    spatial=RTHandles.Alloc(w,h,colorFormat:GraphicsFormat.R32G32B32A32_SFloat,filterMode:FilterMode.Point,wrapMode:TextureWrapMode.Clamp,name:"Sparse.Spatial");
                    aux=RTHandles.Alloc(w,h,colorFormat:GraphicsFormat.R32G32B32A32_SFloat,filterMode:FilterMode.Point,wrapMode:TextureWrapMode.Clamp,name:"Sparse.Aux");
                    if(!bypass)result=RTHandles.Alloc(w,h,colorFormat:GraphicsFormat.R32_SFloat,enableRandomWrite:true,filterMode:FilterMode.Bilinear,wrapMode:TextureWrapMode.Clamp,name:"Sparse.Result");
                }
                catch{Dispose();throw;}
            }
            // 释放本对象持有的渲染、推理或临时资源。
            public void Dispose(){compute?.Dispose();spatial?.Release();aux?.Release();result?.Release();compute=null;spatial=null;aux=null;result=null;}
        }
        sealed class Reset:ScriptableRenderPass
        {
            sealed class Data{}
            // 向渲染图声明本通道读取和写入的资源，并注册实际渲染命令。
            public override void RecordRenderGraph(RenderGraph graph,ContextContainer frameData)
            {using(var b=graph.AddRasterRenderPass<Data>("SparseShadow.Reset",out _)){b.AllowGlobalStateModification(true);b.AllowPassCulling(false);b.SetRenderFunc((Data d,RasterGraphContext c)=>c.cmd.SetGlobalFloat("_SparseShadowActive",0));}}
        }
        sealed class Pass:ScriptableRenderPass
        {
            readonly BackboneCaptureRendererFeature owner;
            // 初始化 Pass，保存构造参数及后续操作所需的状态。
            public Pass(BackboneCaptureRendererFeature value){owner=value;}
            sealed class Input {public RendererListHandle list;public bool rawBlocker;}
            sealed class Infer {public State state;public Vector4 light;}
            sealed class Publish{public Vector4 size;}
            // 向渲染图声明本通道读取和写入的资源，并注册实际渲染命令。
            public override void RecordRenderGraph(RenderGraph graph,ContextContainer frameData)
            {
                var cameraData=frameData.Get<UniversalCameraData>();var lightData=frameData.Get<UniversalLightData>();var resource=frameData.Get<UniversalResourceData>();var rendering=frameData.Get<UniversalRenderingData>();
                var camera=cameraData.camera;var opt=camera.GetComponent<BackboneCaptureCamera>();
                if(lightData.mainLightIndex<0||!resource.mainShadowsTexture.IsValid())return;
                var light=lightData.visibleLights[lightData.mainLightIndex];if(light.lightType!=LightType.Directional||light.light==null||light.light.shadows==LightShadows.None)return;
                State state;
                try
                {
                    owner.states.TryGetValue(camera,out state);
                    if(state!=null&&(state.model!=owner.model||state.contract!=owner.contract||state.contractText!=owner.contract.text||state.kernel!=owner.fusedNetwork||state.width!=opt.size.x||state.height!=opt.size.y||state.fused!=opt.useCompute||state.halfPrecision!=owner.halfPrecisionCompute||state.bypass!=opt.bypassNetwork)){state.Dispose();owner.states.Remove(camera);state=null;}
                    if(state==null){state=new State(camera,owner.model,owner.contract,opt.size.x,opt.size.y,owner.fusedNetwork,opt.useCompute,owner.halfPrecisionCompute,opt.bypassNetwork);owner.states.Add(camera,state);}LastFailure=null;
                }
                catch(Exception e){if(LastFailure!=e.Message)Debug.LogWarning("Sparse fallback: "+e.Message);LastFailure=e.Message;return;}
                var s=graph.ImportTexture(state.spatial);var a=graph.ImportTexture(state.aux);var output=state.bypass?s:graph.ImportTexture(state.result);
                var depth=graph.CreateTexture(new TextureDesc(state.width,state.height){name="Sparse.Depth",depthBufferBits=DepthBits.Depth24,clearBuffer=true});
                var drawing=new DrawingSettings(new ShaderTagId("SparseShadowInputs"),new SortingSettings(camera){criteria=SortingCriteria.CommonOpaque}){enableInstancing=true,perObjectData=PerObjectData.None};
                var list=graph.CreateRendererList(new RendererListParams(rendering.cullResults,drawing,new FilteringSettings(RenderQueueRange.opaque,(1<<27)|(1<<28))));
                using(var b=graph.AddRasterRenderPass<Input>("SparseShadow.InputsPCSS8",out var d))
                {
                    d.list=list;d.rawBlocker=state.rawBlocker;b.AllowGlobalStateModification(true);b.UseRendererList(list);b.SetRenderAttachment(s,0,AccessFlags.Write);b.SetRenderAttachment(a,1,AccessFlags.Write);b.SetRenderAttachmentDepth(depth,AccessFlags.Write);
                    b.UseTexture(resource.mainShadowsTexture,AccessFlags.Read);b.UseAllGlobalTextures(true);
                    b.SetRenderFunc((Input data,RasterGraphContext c)=>{c.cmd.ClearRenderTarget(RTClearFlags.All,Color.clear,1,0);c.cmd.SetGlobalFloat("_SparseRawBlocker",data.rawBlocker?1:0);c.cmd.DrawRendererList(data.list);c.cmd.SetGlobalFloat("_SparseRawBlocker",0);});
                }
                var direction=camera.worldToCameraMatrix.MultiplyVector(-light.light.transform.forward).normalized;
                if(!state.bypass)using(var b=graph.AddUnsafePass<Infer>("SparseShadow.Inference",out var d))
                {
                    d.state=state;d.light=new Vector4(direction.x,direction.y,direction.z,opt.radiusDegrees*Mathf.Deg2Rad);
                    b.UseTexture(s,AccessFlags.Read);b.UseTexture(a,AccessFlags.Read);b.UseTexture(output,AccessFlags.Write);b.AllowPassCulling(false);
                    b.SetRenderFunc((Infer data,UnsafeGraphContext c)=>{var cmd=CommandBufferHelpers.GetNativeCommandBuffer(c.cmd);data.state.compute.Schedule(cmd,data.state.spatial.rt,data.state.aux.rt,data.state.result.rt,data.light);ScheduledFrames++;});
                }
                using(var b=graph.AddRasterRenderPass<Publish>("SparseShadow.Publish",out var publication))
                {
                    publication.size=new Vector4(state.width,state.height,1f/state.width,1f/state.height);
                    b.UseTexture(s,AccessFlags.Read);b.UseTexture(a,AccessFlags.Read);
                    b.SetGlobalTextureAfterPass(s,Shader.PropertyToID("_SparseSpatialTexture"));b.SetGlobalTextureAfterPass(a,Shader.PropertyToID("_SparseAuxTexture"));
                    b.UseTexture(output,AccessFlags.Read);b.SetGlobalTextureAfterPass(output,Shader.PropertyToID("_SparseShadowTexture"));b.AllowGlobalStateModification(true);b.AllowPassCulling(false);
                    b.SetRenderFunc((Publish d,RasterGraphContext c)=>{c.cmd.SetGlobalVector("_SparseShadowSize",d.size);c.cmd.SetGlobalFloat("_SparseShadowActive",1);});
                }
            }
        }
    }
}
