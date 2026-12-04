using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using UnityEngine.Rendering.RenderGraphModule;
using UnityEngine.Rendering.Universal;

namespace NeuralShadow.V14
{
    public sealed class NeuralShadowRendererFeature : ScriptableRendererFeature
    {
        public NeuralShadowSettings settings;
        public bool waterSurface = true;
        readonly Dictionary<(Camera,bool),State> states = new();
        readonly List<(Camera,bool)> stale = new();
        ShadowPass opaque,water;
        ResetPass reset;
        ComputeShader packing;
        public static string LastStatus {get;private set;}="System cascades";
        public long AllocatedBytes {get{long n=0;foreach(var s in states.Values)n+=s.Bytes;return n;}}
        // 返回当前保存的状态数量。
        public int ActiveStates=>states.Count;
        public int ScheduledFrames {get;private set;}
        // 创建并配置渲染通道，指定其在 URP 流程中的执行时机。
        public override void Create()
        {
            RenderPipelineManager.beginCameraRendering-=BeforeCamera;
            RenderPipelineManager.beginCameraRendering+=BeforeCamera;
            ReleaseAll();
            packing=Resources.Load<ComputeShader>("NeuralShadowV14/PackShadow");
            reset=new ResetPass {renderPassEvent=RenderPassEvent.BeforeRendering};
            opaque=new ShadowPass(this,false){renderPassEvent=(RenderPassEvent)((int)RenderPassEvent.BeforeRenderingOpaques-1)};
            water=new ShadowPass(this,true){renderPassEvent=(RenderPassEvent)((int)RenderPassEvent.BeforeRenderingTransparents-4)};
        }
        // 在目标相机渲染前准备本帧的实验状态。
        void BeforeCamera(ScriptableRenderContext context,Camera camera)
        {
            Shader.SetGlobalFloat("_NSV14Enabled",0);Shader.SetGlobalFloat("_NSV14WaterEnabled",0);
            if(!isActive||settings==null||settings.mode!=ShadowMode.V14)ReleaseAll();
        }
        // 根据当前相机与功能开关，将所需阴影通道加入 URP 渲染队列。
        public override void AddRenderPasses(ScriptableRenderer renderer,ref RenderingData data)
        {
            renderer.EnqueuePass(reset);
            stale.Clear();foreach(var p in states)if(p.Key.Item1==null||!p.Key.Item1.gameObject.activeInHierarchy)stale.Add(p.Key);
            foreach(var key in stale){states[key].Dispose();states.Remove(key);}
            var camera=data.cameraData.camera;
            string reason=null;
            if(settings==null||settings.mode!=ShadowMode.V14)reason="System cascades";
            else if(settings.spatialNetwork==null||settings.fusionNetwork==null||packing==null)reason="System: missing kernels";
            else if(!SystemInfo.supportsComputeShaders||SystemInfo.graphicsDeviceType!=GraphicsDeviceType.Direct3D11)reason="System: V14 requires verified D3D11 compute";
            else if(data.cameraData.renderType!=CameraRenderType.Base||camera.stereoEnabled||camera.orthographic)reason="System: unsupported camera projection";
            else if(data.cameraData.cameraTargetDescriptor.msaaSamples>1||data.cameraData.cameraTargetDescriptor.useDynamicScale)reason="System: MSAA/dynamic resolution not qualified";
            else if(camera.cameraType==CameraType.Reflection||camera.cameraType==CameraType.Preview||camera.cameraType==CameraType.SceneView&&!settings.sceneView)reason="System: auxiliary camera";
            if(reason!=null)
            {
                Release(camera);
                if(camera.cameraType==CameraType.Game)LastStatus=reason;
                return;
            }
            renderer.EnqueuePass(opaque);if(waterSurface)renderer.EnqueuePass(water);
        }
        // 释放当前分配的资源，供销毁或重新初始化使用。
        void Release(Camera camera){foreach(bool domain in new[]{false,true})if(states.Remove((camera,domain),out var s))s.Dispose();}
        // 释放当前对象持有的全部渲染资源。
        public void ReleaseAll(){foreach(var s in states.Values)s.Dispose();states.Clear();Shader.SetGlobalFloat("_NSV14Enabled",0);Shader.SetGlobalFloat("_NSV14WaterEnabled",0);}
        // 释放本对象持有的渲染、推理或临时资源。
        protected override void Dispose(bool disposing){RenderPipelineManager.beginCameraRendering-=BeforeCamera;ReleaseAll();}
        // 尝试取得可供后续渲染读取的阴影输出。
        public bool TryGetOutput(Camera camera,bool water,out RenderTexture texture){texture=states.TryGetValue((camera,water),out var s)?s.output.rt:null;return texture!=null;}
        // 尝试取得当前帧的输入纹理及相关状态。
        public bool TryGetInputs(Camera camera,out RenderTexture inputs,out RenderTexture geometry,out RenderTexture motion,out RenderTexture classic)
            =>TryGetInputs(camera,false,out inputs,out geometry,out motion,out classic);
        // 尝试取得当前帧的输入纹理及相关状态。
        public bool TryGetInputs(Camera camera,bool waterDomain,out RenderTexture inputs,out RenderTexture geometry,out RenderTexture motion,out RenderTexture classic)
        {
            inputs=geometry=motion=classic=null;if(!states.TryGetValue((camera,waterDomain),out var s))return false;
            inputs=s.inputs.rt;geometry=s.geometry.rt;motion=s.motion.rt;classic=s.classic.rt;return true;
        }
        sealed class State : IDisposable
        {
            public int width,height,revision,cascades;public float radius;public Light sun;public ComputeShader v3,v14;
            public RTHandle spatial,aux,spatialResult,inputs,geometry,motion,classic,output,receiver,diagnostic;
            public FrozenSpatialInference spatialRunner;public V14CompactInference fusionRunner;
            public Matrix4x4 view,projection;public Vector3 cameraPosition,lightDirection;public Quaternion cameraRotation;public bool initialized;
            // 统计当前相机状态的推理缓冲与纹理占用字节数。
            public long Bytes=>spatialRunner.Bytes+fusionRunner.AllocatedBufferBytes+64L*width*height+36L*spatial.rt.width*spatial.rt.height+16;
            // 初始化 State，保存构造参数及后续操作所需的状态。
            public State(int w,int h,NeuralShadowSettings config)
            {
                width=w;height=h;revision=config.revision;v3=config.spatialNetwork;v14=config.fusionNetwork;
                try
                {
                    // 创建当前分辨率下可随机写入的线性渲染纹理。
                    RTHandle T(string n,int x,int y,GraphicsFormat f,bool rw=false)=>RTHandles.Alloc(x,y,colorFormat:f,enableRandomWrite:rw,filterMode:FilterMode.Point,wrapMode:TextureWrapMode.Clamp,name:"NSV14."+n);
                    int sw=Math.Max(2,(w+1)/2),sh=Math.Max(2,(h+1)/2);
                    spatial=T("Spatial",sw,sh,GraphicsFormat.R32G32B32A32_SFloat);aux=T("Aux",sw,sh,GraphicsFormat.R32G32B32A32_SFloat);spatialResult=T("V3",sw,sh,GraphicsFormat.R32_SFloat,true);
                    inputs=T("Inputs",w,h,GraphicsFormat.R32G32B32A32_SFloat);geometry=T("Geometry",w,h,GraphicsFormat.R32G32B32A32_SFloat);motion=T("Motion",w,h,GraphicsFormat.R32G32B32A32_SFloat);
                    classic=T("PCSS32",w,h,GraphicsFormat.R32_SFloat);output=T("Visibility",w,h,GraphicsFormat.R32_SFloat,true);diagnostic=T("Diagnostic",1,1,GraphicsFormat.R32G32B32A32_SFloat,true);
                    receiver=T("Receiver",w,h,GraphicsFormat.R32G32_SFloat,true);
                    spatialRunner=new FrozenSpatialInference(v3);fusionRunner=new V14CompactInference(v14);
                }catch{Dispose();throw;}
            }
            // 释放本对象持有的渲染、推理或临时资源。
            public void Dispose(){spatialRunner?.Dispose();fusionRunner?.Dispose();foreach(var t in new[]{spatial,aux,spatialResult,inputs,geometry,motion,classic,output,receiver,diagnostic})t?.Release();}
        }
        sealed class ResetPass : ScriptableRenderPass
        {
            sealed class Data{}
            // 向渲染图声明本通道读取和写入的资源，并注册实际渲染命令。
            public override void RecordRenderGraph(RenderGraph graph,ContextContainer frame)
            {
                using(var b=graph.AddRasterRenderPass<Data>("NSV14.Reset",out _))
                {b.AllowGlobalStateModification(true);b.AllowPassCulling(false);b.SetRenderFunc((Data d,RasterGraphContext c)=>{c.cmd.SetGlobalFloat("_NSV14Enabled",0);c.cmd.SetGlobalFloat("_NSV14WaterEnabled",0);});}
            }
        }
        sealed class ShadowPass : ScriptableRenderPass
        {
            readonly NeuralShadowRendererFeature owner;readonly bool water;
            // 初始化 ShadowPass，保存构造参数及后续操作所需的状态。
            public ShadowPass(NeuralShadowRendererFeature owner,bool water){this.owner=owner;this.water=water;}
            sealed class DrawData{public RendererListHandle list;public Vector4 size,sparseSize;public Matrix4x4 view,projection;public float radius;public int cascades;}
            sealed class InferData{public State state;public Vector4 light;public bool reset;}
            sealed class PackData{public State state;public ComputeShader shader;}
            sealed class PublishData{public bool water;}
            // 向渲染图声明本通道读取和写入的资源，并注册实际渲染命令。
            public override void RecordRenderGraph(RenderGraph graph,ContextContainer frame)
            {
                var cd=frame.Get<UniversalCameraData>();var camera=cd.camera;var lights=frame.Get<UniversalLightData>();var resources=frame.Get<UniversalResourceData>();
                if(water&&!NeuralShadowReceiverRegistry.PrepareWater(camera)){if(owner.states.Remove((camera,true),out var oldWater))oldWater.Dispose();return;}
                var shadow=frame.Get<UniversalShadowData>();var rendering=frame.Get<UniversalRenderingData>();
                
                if(lights.mainLightIndex<0||!resources.mainShadowsTexture.IsValid()){owner.Release(camera);return;}
                var sun=lights.visibleLights[lights.mainLightIndex];
                if(sun.lightType!=LightType.Directional||sun.light==null||sun.light.shadows==LightShadows.None){owner.Release(camera);return;}
                int w=cd.cameraTargetDescriptor.width,h=cd.cameraTargetDescriptor.height;
                if(w<2||h<2||w>4096||h>4096){owner.Release(camera);if(camera.cameraType==CameraType.Game)LastStatus="System: resolution outside 2-4096";return;}
                var key=(camera,water);var config=owner.settings;owner.states.TryGetValue(key,out var state);
                if(state!=null&&(state.width!=w||state.height!=h||state.v3!=config.spatialNetwork||state.v14!=config.fusionNetwork)){state.Dispose();owner.states.Remove(key);state=null;}
                try{if(state==null){state=new State(w,h,config);owner.states.Add(key,state);NeuralShadowReceiverRegistry.Refresh();}}
                catch(Exception e){LastStatus="System: "+e.Message;Debug.LogWarning("V14 fallback: "+e.Message);return;}
                bool reset=!state.initialized||state.revision!=config.revision||state.radius!=config.lightRadiusDegrees||state.sun!=sun.light||state.cascades!=shadow.mainLightShadowCascadesCount||Vector3.Distance(state.cameraPosition,camera.transform.position)>5||Quaternion.Angle(state.cameraRotation,camera.transform.rotation)>30||Vector3.Angle(state.lightDirection,-sun.light.transform.forward)>10||state.projection!=camera.projectionMatrix;
                var prevView=reset?camera.worldToCameraMatrix:state.view;var prevProjection=reset?camera.projectionMatrix:state.projection;
                state.view=camera.worldToCameraMatrix;state.projection=camera.projectionMatrix;state.cameraPosition=camera.transform.position;state.lightDirection=-sun.light.transform.forward;state.revision=config.revision;state.initialized=true;
                state.radius=config.lightRadiusDegrees;state.sun=sun.light;state.cascades=shadow.mainLightShadowCascadesCount;state.cameraRotation=camera.transform.rotation;
                // 按着色器通道标签和剔除条件创建渲染器列表。
                RendererListHandle List(string tag,int mask)
                {
                    var draw=RenderingUtils.CreateDrawingSettings(new ShaderTagId(tag),rendering,cd,lights,SortingCriteria.CommonOpaque);
                    draw.perObjectData|=PerObjectData.MotionVectors;draw.enableInstancing=true;
                    return graph.CreateRendererList(new RendererListParams(rendering.cullResults,draw,new FilteringSettings(RenderQueueRange.opaque,mask)));
                }
                int receive=config.receiverLayers.value & camera.cullingMask;
                var s=graph.ImportTexture(state.spatial);var a=graph.ImportTexture(state.aux);var v3=graph.ImportTexture(state.spatialResult);
                var n=graph.ImportTexture(state.inputs);var g=graph.ImportTexture(state.geometry);var m=graph.ImportTexture(state.motion);var c=graph.ImportTexture(state.classic);var output=graph.ImportTexture(state.output);var diag=graph.ImportTexture(state.diagnostic);var receiver=graph.ImportTexture(state.receiver);
                // 向渲染图加入遮挡深度及几何输入通道，为神经阴影提供可见表面数据。
                void Geometry(bool native)
                {
                    int rw=native?w:state.spatial.rt.width,rh=native?h:state.spatial.rt.height;
                    var depth=graph.CreateTexture(new TextureDesc(rw,rh){name="NSV14.InputDepth",depthBufferBits=DepthBits.Depth24,clearBuffer=true});
                    var occluders=List("DepthOnly",camera.cullingMask);
                    using(var b=graph.AddRasterRenderPass<DrawData>("NSV14.OccluderDepth",out var d))
                    {d.list=occluders;b.UseRendererList(occluders);b.SetRenderAttachmentDepth(depth,AccessFlags.Write);b.SetRenderFunc((DrawData data,RasterGraphContext ctx)=>ctx.cmd.DrawRendererList(data.list));}
                    var list=List(water?(native?"NSV14WaterNative":"NSV14WaterSparse"):(native?"NSV14Native":"NSV14Sparse"),receive);
                    using(var b=graph.AddRasterRenderPass<DrawData>(native?"NSV14.NativeInputs":"NSV14.SparseInputs",out var d))
                    {
                        d.list=list;d.size=new Vector4(rw,rh,1f/rw,1f/rh);d.sparseSize=new Vector4(state.spatial.rt.width,state.spatial.rt.height,1f/state.spatial.rt.width,1f/state.spatial.rt.height);d.view=prevView;d.projection=prevProjection;d.radius=config.lightRadiusDegrees;d.cascades=shadow.mainLightShadowCascadesCount;
                        b.UseRendererList(list);b.UseAllGlobalTextures(true);b.UseTexture(resources.mainShadowsTexture,AccessFlags.Read);b.AllowGlobalStateModification(true);
                        b.SetRenderAttachment(native?n:s,0,AccessFlags.Write);b.SetRenderAttachment(native?g:a,1,AccessFlags.Write);
                        if(native){b.SetRenderAttachment(m,2,AccessFlags.Write);b.SetRenderAttachment(c,3,AccessFlags.Write);b.UseTexture(s,AccessFlags.Read);b.UseTexture(a,AccessFlags.Read);b.UseTexture(v3,AccessFlags.Read);}
                        b.SetRenderAttachmentDepth(depth,AccessFlags.ReadWrite);
                        b.SetRenderFunc((DrawData data,RasterGraphContext ctx)=>
                        {
                            ctx.cmd.SetGlobalVector("_NSV14InputSize",data.size);ctx.cmd.SetGlobalVector("_NSV14SparseSize",data.sparseSize);
                            ctx.cmd.SetGlobalMatrix("_NSV14PreviousView",data.view);ctx.cmd.SetGlobalMatrix("_NSV14PreviousProjection",data.projection);
                            ctx.cmd.SetGlobalFloat("_NSV14RadiusDegrees",data.radius);ctx.cmd.SetGlobalInt("_NSV14CascadeCount",data.cascades);
                            ctx.cmd.ClearRenderTarget(RTClearFlags.Color,Color.clear,1,0);ctx.cmd.DrawRendererList(data.list);
                        });
                    }
                }
                Geometry(false);
                var light=camera.worldToCameraMatrix.MultiplyVector(-sun.light.transform.forward).normalized;
                using(var b=graph.AddUnsafePass<InferData>("NSV14.V3",out var d))
                {d.state=state;d.light=new Vector4(light.x,light.y,light.z,config.lightRadiusDegrees*Mathf.Deg2Rad);b.UseTexture(s,AccessFlags.Read);b.UseTexture(a,AccessFlags.Read);b.UseTexture(v3,AccessFlags.Write);b.AllowPassCulling(false);b.SetRenderFunc((InferData data,UnsafeGraphContext ctx)=>data.state.spatialRunner.Schedule(CommandBufferHelpers.GetNativeCommandBuffer(ctx.cmd),data.state.spatial.rt,data.state.aux.rt,data.state.spatialResult.rt,data.light));}
                using(var b=graph.AddRasterRenderPass<PublishData>("NSV14.PublishSpatial",out _))
                {b.UseTexture(s,AccessFlags.Read);b.UseTexture(a,AccessFlags.Read);b.UseTexture(v3,AccessFlags.Read);b.SetGlobalTextureAfterPass(s,Shader.PropertyToID("_NSV14Spatial"));b.SetGlobalTextureAfterPass(a,Shader.PropertyToID("_NSV14Aux"));b.SetGlobalTextureAfterPass(v3,Shader.PropertyToID("_NSV14SpatialResult"));b.AllowPassCulling(false);b.SetRenderFunc((PublishData d,RasterGraphContext c)=>{});}
                Geometry(true);
                using(var b=graph.AddUnsafePass<InferData>("NSV14.Fuse",out var d))
                {d.state=state;d.reset=reset;foreach(var t in new[]{n,g,m,c})b.UseTexture(t,AccessFlags.Read);b.UseTexture(output,AccessFlags.Write);b.UseTexture(diag,AccessFlags.Write);b.AllowPassCulling(false);b.SetRenderFunc((InferData data,UnsafeGraphContext ctx)=>{var q=data.state;q.fusionRunner.Schedule(CommandBufferHelpers.GetNativeCommandBuffer(ctx.cmd),q.inputs.rt,q.geometry.rt,q.motion.rt,q.classic.rt,q.output.rt,q.diagnostic.rt,data.reset,true,false);});}
                using(var b=graph.AddUnsafePass<PackData>("NSV14.PackReceiver",out var d))
                {
                    d.state=state;d.shader=owner.packing;b.UseTexture(output,AccessFlags.Read);b.UseTexture(g,AccessFlags.Read);b.UseTexture(receiver,AccessFlags.Write);b.AllowPassCulling(false);
                    b.SetRenderFunc((PackData data,UnsafeGraphContext ctx)=>{var q=data.state;var cmd=CommandBufferHelpers.GetNativeCommandBuffer(ctx.cmd);int kernel=data.shader.FindKernel("Pack");cmd.SetComputeIntParams(data.shader,"_Size",q.width,q.height);cmd.SetComputeTextureParam(data.shader,kernel,"_Visibility",q.output);cmd.SetComputeTextureParam(data.shader,kernel,"_Geometry",q.geometry);cmd.SetComputeTextureParam(data.shader,kernel,"_Receiver",q.receiver);cmd.DispatchCompute(data.shader,kernel,(q.width+7)/8,(q.height+7)/8,1);});
                }
                using(var b=graph.AddRasterRenderPass<PublishData>("NSV14.Publish",out var d))
                {d.water=water;b.UseTexture(receiver,AccessFlags.Read);b.SetGlobalTextureAfterPass(receiver,Shader.PropertyToID(water?"_NSV14WaterShadow":"_NSV14Shadow"));b.AllowGlobalStateModification(true);b.AllowPassCulling(false);b.SetRenderFunc((PublishData data,RasterGraphContext ctx)=>ctx.cmd.SetGlobalFloat(data.water?"_NSV14WaterEnabled":"_NSV14Enabled",1));}
                owner.ScheduledFrames++;if(camera.cameraType==CameraType.Game)LastStatus="V14 / frozen FP32";
            }
        }
    }
}
