using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Debug=UnityEngine.Debug;
namespace NeuralShadow.Capture
{
    public sealed class ShadowDatasetCapture:MonoBehaviour
    {
        public ComputeShader accumulator;public Shader diagnosticShader;
        Camera view;ShadowCaptureContext study;BackboneCaptureCamera sparse;BackboneCaptureBinding binding;UniversalRenderPipelineAsset pipeline;
        ShadowCaptureCase[] cases;ShadowCaptureCase c;ShadowCaptureScene geometry;SurfaceMotionCapture motion;int index,frame,captured,baseMask;bool poseWarmup;string output;
        RenderTexture target,sum,guide,denominator,uniformSum;float oldDepth,oldNormal,oldDistance;int oldAtlas;Quaternion lightRotation;
        readonly List<Task> writes=new List<Task>();
        readonly Stopwatch elapsed=new Stopwatch();readonly string[] methods={"low8","low32","pcss32","v3"};
        [Serializable] public sealed class Refinement {public int samples,check_samples;public double mse;}
        [Serializable] public sealed class FrameReceipt {public ShadowCaptureCase scene;public int frame,objects,receiver_count;public double elapsed_seconds,convergence_mse,repeat_v3_max_abs;public bool controls_skipped,neural_scheduled,cut;public int teacher_samples,teacher_check_samples;public Refinement[] reference_attempts;public Vector3 light_view_direction;public Vector3 camera_position;public Quaternion camera_rotation;public int compression_workers=4;public string reference_sampling;public string buffer_encoding="NSX1: per-channel preceding-word XOR, byte-plane transpose, gzip; bit-exact float32";public string scope="Frozen v3 baseline; same renderer geometry with independent CPU projection sources; authored independent meshes; no inference history";}
        // 读取启动参数并准备本实验的相机、配置和资源，随后进入对应运行流程。
        void Start()
        {
            output=CaptureArguments.Arg("-captureCapture");if(output==null){enabled=false;return;}
            try {
                output=Path.GetFullPath(output);if(Directory.Exists(output))throw new IOException("Exclusive capture required");Directory.CreateDirectory(output);
                string path=Path.GetFullPath(CaptureArguments.Arg("-captureManifest")),split=CaptureArguments.Arg("-captureSplit","validation");
                if(split!="training"&&split!="validation"&&split!="test")throw new ArgumentException("Explicit split required");
                if(split=="test"&&!File.Exists(CaptureArguments.Arg("-captureFreeze","missing")))throw new InvalidOperationException("Sealed test requires development freeze");
                File.Copy(path,output+"/manifest.json");cases=JsonUtility.FromJson<ShadowCaptureManifest>(File.ReadAllText(path)).cases.Where(x=>x.split==split).ToArray();if(cases.Length==0)throw new ArgumentException("Empty split");
                view=GetComponent<Camera>();view.enabled=false;study=GetComponent<ShadowCaptureContext>();study.enabled=false;sparse=GetComponent<BackboneCaptureCamera>();sparse.useCompute=true;binding=GetComponent<BackboneCaptureBinding>();binding.BindBackbone();
                pipeline=(UniversalRenderPipelineAsset)GraphicsSettings.currentRenderPipeline;oldDepth=pipeline.shadowDepthBias;oldNormal=pipeline.shadowNormalBias;oldAtlas=pipeline.mainLightShadowmapResolution;oldDistance=pipeline.shadowDistance;pipeline.shadowDistance=100;
                baseMask=view.cullingMask&~(1<<29);view.cullingMask=baseMask;view.backgroundColor=Color.clear;QualitySettings.vSyncCount=0;Application.targetFrameRate=-1;Application.runInBackground=true;
                elapsed.Start();Create();
            } catch(Exception e){Fail(e);}
        }
        // 按当前用例创建场景对象，并配置相机、光照与渲染资源。
        void Create()
        {
            motion?.Dispose();motion=null;if(geometry!=null){geometry.gameObject.SetActive(false);Destroy(geometry.gameObject);}Release();c=cases[index];
            geometry=ShadowCaptureScene.Create(c,view,study.sun,study.receiverMaterial,study.casterMaterial);sparse.radiusDegrees=c.radius;sparse.size=new Vector2Int(c.width/2,c.height/2);view.aspect=c.width/(float)c.height;view.cullingMask=baseMask;
            target=Texture(RenderTextureFormat.ARGBFloat,24);sum=Texture(RenderTextureFormat.RFloat);guide=Texture(RenderTextureFormat.ARGBFloat);denominator=Texture(RenderTextureFormat.RFloat);uniformSum=Texture(RenderTextureFormat.RFloat);view.targetTexture=target;
            motion=new SurfaceMotionCapture(geometry,diagnosticShader);geometry.Apply(PoseFrame);poseWarmup=true;
        }
        // 将采集序号映射到预设样本帧或连续姿态帧编号。
        int PoseFrame=>c.sample_frames!=null&&c.sample_frames.Length>0?c.sample_frames[frame]:c.start_frame+frame;
        // 每帧推进当前实验阶段，更新场景状态并处理采集或验证结果。
        void Update()
        {
            if(output==null)return;
            // 在 Unity 更新蒙皮渲染缓冲区之前应用下一姿态，再于随后一帧采集。
            if(poseWarmup){poseWarmup=false;return;}
            try {
                lightRotation=study.sun.transform.rotation;study.sun.transform.rotation=lightRotation;string dir=output+"/g"+c.id+"/f"+PoseFrame.ToString("D3");Directory.CreateDirectory(dir);
                Shader.SetGlobalInt("_CaptureDiagnosticMode",-1);view.cullingMask=baseMask;CaptureArguments.Configure("pcss08",sparse,study.sun);Shader.SetGlobalInt("_NSStudyDebug",6);view.Render();Graphics.Blit(target,guide);bool key=PoseFrame==0||PoseFrame==c.trajectory_frames/2||PoseFrame==c.trajectory_frames-1;
                Write(dir+"/native_spatial",Read(target,false));
                Shader.SetGlobalInt("_NSStudyDebug",4);view.Render();var mask=Read(target,true);Write(dir+"/mask",mask);
                Shader.SetGlobalInt("_NSStudyDebug",5);view.Render();var features=Read(target,false);var blocker=new float[mask.Length];for(int i=0;i<blocker.Length;i++)blocker[i]=features[i*4+1];Write(dir+"/blocker",blocker);
                bool controls=true,neural=true;double repeat=0;
                foreach(string method in methods){
                    CaptureArguments.Configure(method,sparse,study.sun);Shader.SetGlobalInt("_NSStudyDebug",1);int before=BackboneCaptureRendererFeature.ScheduledFrames;view.Render();bool ran=BackboneCaptureRendererFeature.ScheduledFrames>before;
                    if(method=="v3")neural&=ran&&BackboneCaptureRendererFeature.LastFailure==null;else controls&=!ran;
                    var values=Read(target,true);Write(dir+"/"+method,values);
                    if(method=="v3"){view.Render();var twice=Read(target,true);for(int i=0;i<values.Length;i++)repeat=Math.Max(repeat,Math.Abs(values[i]-twice[i]));}
                    if(method=="low8"){
                        if(!binding.feature.TryGetCaptureTextures(view,out var ls,out var la,out var lr))throw new InvalidOperationException("Missing low buffers");
                        Write(dir+"/low_spatial",Read(ls,false));Write(dir+"/low_auxiliary",Read(la,false));Shader.SetGlobalInt("_NSStudyDebug",8);view.Render();Write(dir+"/resolve_weights",Read(target,false));
                    }
                    if(key||(c.split!="training"&&(method=="v3"||method=="pcss32")))ColorCapture(dir+"/"+method+".png");
                }
                if(!controls||!neural)throw new InvalidOperationException("Neural/control scheduling failure");
                sparse.enableNeural=false;motion.Prepare(view);motion.WriteSource(dir+"/geometry_sources.json.gz");view.cullingMask=baseMask;
                Shader.SetGlobalInt("_CaptureDiagnosticMode",0);view.Render();Write(dir+"/motion",Read(target,false));Shader.SetGlobalInt("_CaptureDiagnosticMode",1);view.Render();Write(dir+"/geometry",Read(target,false));Shader.SetGlobalInt("_CaptureDiagnosticMode",-1);view.cullingMask=baseMask;
                int samples=int.Parse(CaptureArguments.Arg("-captureTeacherSamples","128")),check=samples*2;var refinements=new List<Refinement>();double mse;float[] first,last;
                while(true){Teacher(samples);first=Read(sum,true);Teacher(check);last=Read(sum,true);double error=0;int n=0;for(int i=0;i<mask.Length;i++)if(mask[i]>.5){double d=first[i]-last[i];error+=d*d;n++;}mse=error/Math.Max(1,n);refinements.Add(new Refinement{samples=samples,check_samples=check,mse=mse});if(mse<=5e-6||check>=int.Parse(CaptureArguments.Arg("-captureTeacherMaxSamples","2048")))break;samples*=2;check*=2;}
                Write(dir+"/teacher",first);Write(dir+"/teacher_check",last);
                Task.WaitAll(writes.ToArray());writes.Clear();
                var receipt=new FrameReceipt{reference_sampling=c.content_version>=11?"MIS uniform projected disk plus visible grazing circular caps; inverse mixture PDF; cosine ratio unchanged":"uniform projected disk",scene=c,frame=PoseFrame,objects=geometry.Surfaces.Length,receiver_count=geometry.Surfaces.Count(r=>r.gameObject.layer==27),elapsed_seconds=elapsed.Elapsed.TotalSeconds,convergence_mse=mse,repeat_v3_max_abs=repeat,controls_skipped=controls,neural_scheduled=neural,cut=c.motion=="reveal_cut"&&PoseFrame==c.trajectory_frames/2,teacher_samples=samples,teacher_check_samples=check,reference_attempts=refinements.ToArray(),light_view_direction=view.worldToCameraMatrix.MultiplyVector(-study.sun.transform.forward).normalized,camera_position=view.transform.position,camera_rotation=view.transform.rotation};
                File.WriteAllText(dir+"/capture.json",JsonUtility.ToJson(receipt,true));captured++;Debug.Log($"SHADOW_CAPTURE id={c.id} frame={PoseFrame} n={check} conv={mse:E3} repeat={repeat:E3} sec={elapsed.Elapsed.TotalSeconds:F1}");
                if(++frame==c.frames){frame=0;if(++index==cases.Length){File.WriteAllText(output+"/complete.json","{\"frames\":"+captured+",\"sequences\":"+cases.Length+",\"seconds\":"+elapsed.Elapsed.TotalSeconds.ToString(System.Globalization.CultureInfo.InvariantCulture)+"}");File.WriteAllText(output+"/model_contract.json",binding.feature.contract.text);enabled=false;Application.Quit(0);return;}Create();}else geometry.Apply(PoseFrame);
            } catch(Exception e){Fail(e);}
        }
        // 按当前实验尺寸创建所需格式的渲染纹理。
        RenderTexture Texture(RenderTextureFormat format,int depth=0){var t=new RenderTexture(c.width,c.height,depth,format,RenderTextureReadWrite.Linear){enableRandomWrite=depth==0};t.Create();return t;}
        // 将渲染目标回读为 CPU 数据，供离线保存与数值比较。
        float[] Read(RenderTexture source,bool scalar)=>CaptureReadback.Read(source,scalar);
        // 将采集的浮点数组保存为二进制数据，供离线分析读取。
        void Write(string path,float[] values)
        {
            if(writes.Count>=4){Task.WaitAny(writes.ToArray());for(int i=writes.Count-1;i>=0;i--)if(writes[i].IsCompleted){writes[i].GetAwaiter().GetResult();writes.RemoveAt(i);}}
            int channels=new[]{"native_spatial","low_spatial","low_auxiliary","resolve_weights","geometry","motion"}.Contains(Path.GetFileName(path))?4:1;
            writes.Add(Task.Run(()=>{
            byte[] bytes=new byte[values.Length*4];Buffer.BlockCopy(values,0,bytes,0,bytes.Length);
            var planes=new byte[bytes.Length];int count=values.Length;
            for(int k=0;k<4;k++)for(int i=0;i<count;i++)planes[k*count+i]=(byte)(bytes[i*4+k]^(i>=channels?bytes[(i-channels)*4+k]:0));
            using(var file=File.Create(path+".f32x.gz"))using(var zip=new System.IO.Compression.GZipStream(file,System.IO.Compression.CompressionLevel.Optimal)){var header=new byte[]{78,83,88,49,(byte)channels,0,0,0};zip.Write(header,0,8);zip.Write(planes,0,planes.Length);}
            }));
        }
        // 累积多次光源方向采样，生成高采样参考阴影。
        void Teacher(int count)
        {
            sparse.enableNeural=false;Shader.SetGlobalInt("_CaptureContactMode",0);pipeline.mainLightShadowmapResolution=8192;pipeline.shadowDepthBias=.02f;pipeline.shadowNormalBias=.05f;Shader.SetGlobalInt("_NSStudyMode",0);Shader.SetGlobalInt("_NSStudyDebug",1);
            var direction=-(lightRotation*Vector3.forward);var tangent=Vector3.Cross(direction,Vector3.up).normalized;var bitangent=Vector3.Cross(direction,tangent).normalized;
            ReferenceDiskSampler.Sample[] samples=null;
            if(c.content_version>=11)samples=ReferenceDiskSampler.Generate(Read(guide,false),view.worldToCameraMatrix.MultiplyVector(direction).normalized,view.worldToCameraMatrix.MultiplyVector(tangent).normalized,view.worldToCameraMatrix.MultiplyVector(bitangent).normalized,Mathf.Tan(c.radius*Mathf.Deg2Rad),count);
            float uniformWeight=0;
            accumulator.SetInts("_Size",c.width,c.height);accumulator.SetInt("_SampleCount",count);accumulator.SetInt("_CosineWeighted",1);
            foreach(int k in new[]{0,1}){accumulator.SetTexture(k,"_UniformSum",uniformSum);accumulator.SetTexture(k,"_Sum",sum);accumulator.SetTexture(k,"_Denominator",denominator);}
            accumulator.SetTexture(0,"_Guide",guide);accumulator.SetTexture(0,"_Sample",target);
            try{for(int s=0;s<count;s++){float angle=s*2.39996323f,r=Mathf.Sqrt((s+.5f)/count)*Mathf.Tan(c.radius*Mathf.Deg2Rad);var disk=samples==null?new Vector2(r*Mathf.Cos(angle),r*Mathf.Sin(angle)):samples[s].point;float importance=samples==null?1:samples[s].importance;uniformWeight+=importance;accumulator.SetFloat("_SampleImportance",importance);var d=samples==null?(direction+r*(Mathf.Cos(angle)*tangent+Mathf.Sin(angle)*bitangent)).normalized:(direction+disk.x*tangent+disk.y*bitangent).normalized;study.sun.transform.rotation=Quaternion.LookRotation(-d,Vector3.up);view.Render();accumulator.SetVector("_DirectionVS",view.worldToCameraMatrix.MultiplyVector(d).normalized);accumulator.SetInt("_SampleIndex",s);accumulator.Dispatch(0,(c.width+7)/8,(c.height+7)/8,1);}accumulator.SetFloat("_UniformWeightSum",uniformWeight);accumulator.Dispatch(1,(c.width+7)/8,(c.height+7)/8,1);}
            finally{study.sun.transform.rotation=lightRotation;pipeline.mainLightShadowmapResolution=oldAtlas;pipeline.shadowDepthBias=oldDepth;pipeline.shadowNormalBias=oldNormal;}
        }
        // 采集指定状态下的颜色输出，用于预览或对比。
        void ColorCapture(string path)
        {
            var color=new RenderTexture(c.width,c.height,24,RenderTextureFormat.ARGB32);color.Create();var tex=new Texture2D(c.width,c.height,TextureFormat.RGB24,false);var previous=RenderTexture.active;
            try{view.targetTexture=color;view.backgroundColor=new Color(.035f,.045f,.065f);Shader.SetGlobalInt("_NSStudyDebug",0);view.Render();RenderTexture.active=color;tex.ReadPixels(new Rect(0,0,c.width,c.height),0,0);tex.Apply();File.WriteAllBytes(path,tex.EncodeToPNG());}
            finally{view.targetTexture=target;view.backgroundColor=Color.clear;RenderTexture.active=previous;color.Release();Destroy(color);Destroy(tex);}
        }

        // 释放当前分配的资源，供销毁或重新初始化使用。
        void Release(){if(view!=null)view.targetTexture=null;foreach(var t in new[]{target,sum,guide,denominator,uniformSum})if(t!=null){if(RenderTexture.active==t)RenderTexture.active=null;t.Release();Destroy(t);}target=sum=guide=denominator=uniformSum=null;}
        // 记录异常并终止当前实验流程，防止失败结果继续进入后续步骤。
        void Fail(Exception e){Debug.LogException(e);if(output!=null)File.WriteAllText(output+"/failure.txt",e.ToString());enabled=false;Application.Quit(1);}
        // 在组件销毁时释放持有的资源，并清理相关回调或状态。
        void OnDestroy(){motion?.Dispose();Release();if(pipeline!=null){pipeline.shadowDistance=oldDistance;pipeline.shadowDepthBias=oldDepth;pipeline.shadowNormalBias=oldNormal;pipeline.mainLightShadowmapResolution=oldAtlas;}if(sparse!=null){sparse.bypassNetwork=false;sparse.enableNeural=false;}}
    }
}
