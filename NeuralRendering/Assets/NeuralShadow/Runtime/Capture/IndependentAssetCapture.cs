using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using NeuralShadow.V14;

namespace NeuralShadow.Capture
{
    // The deployment camera owns model history. A separate reflection camera renders
    // numerical teachers without scheduling or releasing that camera's model state.
    public sealed partial class IndependentAssetCapture : MonoBehaviour
    {
        public V14DemoController demo;
        public ComputeShader accumulator;
        public Shader diagnosticShader;
        Camera view,referenceView;
        IndependentAssetManifest protocol;
        IndependentAssetScene scene;
        RenderTexture target,sum,guide,denominator,uniformSum;
        Material diagnostic;
        string output;
        int caseIndex;
        [Serializable] public sealed class Attempt
        {public int samples,check_samples,receiver_pixels,edge_pixels;public double receiver_mse,edge_mse;}
        [Serializable] public sealed class FrameRecord
        {public int case_id,frame,width,height,teacher_samples,teacher_check_samples,surfaces;public bool stationary,reference_converged;public Attempt[] attempts;public string coordinates="Top-left row-major float32 gzip";}
        [Serializable] public sealed class Complete
        {public bool complete,limited;public int frames,cases,unconverged;public string scope;}
        void Start()
        {
            output=CaptureArguments.Arg("-assetCapture")??CaptureArguments.Arg("-assetPresented");
            if(output==null){enabled=false;return;}
            try
            {
                output=Path.GetFullPath(output);if(Directory.Exists(output))throw new IOException("Choose a new asset validation output");
                Directory.CreateDirectory(output);File.WriteAllText(output+"/protocol.json",demo.independentManifest.text);
                protocol=JsonUtility.FromJson<IndependentAssetManifest>(demo.independentManifest.text);
                GraphicsSettings.defaultRenderPipeline=demo.pipeline;QualitySettings.renderPipeline=demo.pipeline;
                view=GetComponent<Camera>();view.enabled=false;view.cullingMask=1<<27;
                QualitySettings.vSyncCount=0;Application.targetFrameRate=-1;Application.runInBackground=true;
                if(CaptureArguments.Arg("-assetPresented")!=null){StartCoroutine(Guard(Presented()));return;}
                if(diagnosticShader==null)throw new InvalidOperationException("Missing current reference shader");
                diagnostic=new Material(diagnosticShader);diagnostic.SetFloat("_NSStudyReceiver",1);
                referenceView=new GameObject("Numerical reference camera").AddComponent<Camera>();referenceView.CopyFrom(view);
                referenceView.cameraType=CameraType.Reflection;referenceView.enabled=false;
                referenceView.gameObject.AddComponent<UniversalAdditionalCameraData>().SetRenderer(0);
                StartCoroutine(Guard(Capture()));
            }catch(Exception e){Fail(e);}
        }
        IEnumerator Guard(IEnumerator task)
        {
            while(true){bool more;object next;try{more=task.MoveNext();next=more?task.Current:null;}catch(Exception e){Fail(e);yield break;}if(!more)yield break;yield return next;}
        }
        void CreateCase(int index)
        {
            scene?.Dispose();demo.feature.ReleaseAll();caseIndex=index;
            var spec=protocol.cases[index];scene=new IndependentAssetScene(spec,demo.independentModels[spec.asset],demo.receiver,view,demo.sun);
            demo.settings.mode=ShadowMode.V14;demo.settings.lightRadiusDegrees=spec.radius;demo.settings.ResetHistory();
            NeuralShadowReceiverRegistry.Refresh();
            AssignSurfaceIds();
        }
        void AssignSurfaceIds()
        {
            for(int i=0;i<scene.Surfaces.Length;i++)
            {var block=new MaterialPropertyBlock();scene.Surfaces[i].GetPropertyBlock(block);block.SetFloat("_NSV14ObjectId",i+1);scene.Surfaces[i].SetPropertyBlock(block);}
        }
        RenderTexture Texture(int width,int height,RenderTextureFormat format,int depth=0)
        {var result=new RenderTexture(width,height,depth,format,RenderTextureReadWrite.Linear){enableRandomWrite=depth==0};result.Create();return result;}
        void Resize(int width,int height)
        {
            ReleaseTargets();target=Texture(width,height,RenderTextureFormat.ARGBFloat,24);
            sum=Texture(width,height,RenderTextureFormat.RFloat);guide=Texture(width,height,RenderTextureFormat.ARGBFloat);
            denominator=Texture(width,height,RenderTextureFormat.RFloat);uniformSum=Texture(width,height,RenderTextureFormat.RFloat);
            view.targetTexture=referenceView.targetTexture=target;view.aspect=referenceView.aspect=width/(float)height;
        }
        static float[] Read(RenderTexture texture,bool scalar)=>CaptureReadback.Read(texture,scalar);
        static void Write(string folder,string name,float[] values)
        {
            var bytes=new byte[values.Length*4];Buffer.BlockCopy(values,0,bytes,0,bytes.Length);
            using(var stream=File.Create(folder+"/"+name+".f32.gz"))using(var compressed=new GZipStream(stream,System.IO.Compression.CompressionLevel.Fastest))compressed.Write(bytes,0,bytes.Length);
        }
        IEnumerator Capture()
        {
            int cases=int.Parse(CaptureArguments.Arg("-assetCaptureCases",protocol.cases.Length.ToString()));
            int frames=int.Parse(CaptureArguments.Arg("-assetCaptureFrames",protocol.dynamic_frames.ToString()));
            if(cases<1||cases>protocol.cases.Length||frames<1||frames>protocol.dynamic_frames)throw new ArgumentOutOfRangeException("Capture limits");
            int count=0,unconverged=0;
            foreach(bool stationary in new[]{false,true})
            {
                Resize(stationary?protocol.static_width:protocol.dynamic_width,stationary?protocol.static_height:protocol.dynamic_height);
                for(int index=0;index<cases;index++)
                {
                    CreateCase(index);
                    // Initial state allocation refreshes the runtime registry. Assign the
                    // protocol's local ground=1/asset>1 IDs after that allocation, then reset.
                    scene.Apply(0);yield return null;view.Render();AssignSurfaceIds();demo.settings.ResetHistory();
                    for(int frame=0;frame<frames;frame++)
                    {
                        scene.Apply(stationary?0:frame);yield return null;
                        int before=demo.feature.ScheduledFrames;view.Render();
                        if(demo.feature.ScheduledFrames!=before+1)throw new InvalidOperationException("V14 did not schedule exactly once");
                        if(stationary&&frame!=frames-1)continue;
                        string folder=output+"/"+(stationary?"static":"dynamic")+"/c"+index+"/f"+frame.ToString("D3");Directory.CreateDirectory(folder);
                        if(!demo.feature.TryGetInputs(view,out var packedTexture,out var geometry,out var motion,out var classic)||!demo.feature.TryGetOutput(view,false,out var prediction))throw new InvalidOperationException("Current model inputs unavailable");
                        var packed=Read(packedTexture,false);int pixels=target.width*target.height;
                        var mask=new float[pixels];var spatial=new float[pixels];var raw=new float[pixels];var coverage=new float[pixels];
                        for(int i=0;i<pixels;i++){raw[i]=packed[i*4];spatial[i]=packed[i*4+1];coverage[i]=packed[i*4+2];mask[i]=packed[i*4+3];}
                        Write(folder,"v14",Read(prediction,true));Write(folder,"v3",spatial);Write(folder,"pcss32",Read(classic,true));
                        Write(folder,"raw8",raw);Write(folder,"coverage",coverage);Write(folder,"mask",mask);Write(folder,"geometry",Read(geometry,false));Write(folder,"motion",Read(motion,false));
                        var originals=new Material[scene.Surfaces.Length][];
                        for(int i=0;i<scene.Surfaces.Length;i++){originals[i]=scene.Surfaces[i].sharedMaterials;var replacement=new Material[originals[i].Length];Array.Fill(replacement,diagnostic);scene.Surfaces[i].sharedMaterials=replacement;}
                        var attempts=new List<Attempt>();float[] first=null,last=null;Attempt measured=null;int samples=protocol.teacher_start;
                        try
                        {
                            referenceView.transform.SetPositionAndRotation(view.transform.position,view.transform.rotation);referenceView.fieldOfView=view.fieldOfView;referenceView.nearClipPlane=view.nearClipPlane;referenceView.farClipPlane=view.farClipPlane;
                            Shader.SetGlobalInt("_NSStudyMode",0);Shader.SetGlobalInt("_SparseShadowActive",0);Shader.SetGlobalInt("_CaptureDiagnosticMode",-1);Shader.SetGlobalFloat("_NSStudyRadiusDegrees",protocol.cases[index].radius);
                            Shader.SetGlobalInt("_NSStudyDebug",6);referenceView.Render();Graphics.Blit(target,guide);var guideValues=Read(guide,false);
                            Shader.SetGlobalInt("_NSStudyDebug",5);referenceView.Render();var native=Read(target,false);var blocker=new float[pixels];for(int i=0;i<pixels;i++)blocker[i]=native[i*4+1];Write(folder,"blocker",blocker);
                            while(true)
                            {
                                Teacher(samples,guideValues);first=Read(sum,true);Teacher(samples*2,guideValues);last=Read(sum,true);
                                double error=0,edgeError=0;int selected=0,edge=0;
                                for(int i=0;i<pixels;i++)if(mask[i]>.5f){double d=first[i]-last[i];error+=d*d;selected++;if(last[i]>.005f&&last[i]<.995f){edgeError+=d*d;edge++;}}
                                measured=new Attempt{samples=samples,check_samples=samples*2,receiver_mse=error/Math.Max(1,selected),edge_mse=edgeError/Math.Max(1,edge),receiver_pixels=selected,edge_pixels=edge};attempts.Add(measured);
                                if(measured.receiver_mse<=protocol.teacher_receiver_mse_max&&measured.edge_mse<=protocol.teacher_edge_mse_max||samples*2>=protocol.teacher_max)break;samples*=2;
                            }
                        }
                        finally{for(int i=0;i<scene.Surfaces.Length;i++)scene.Surfaces[i].sharedMaterials=originals[i];Shader.SetGlobalInt("_NSStudyDebug",0);}
                        if(demo.feature.ScheduledFrames!=before+1)throw new InvalidOperationException("Reference camera changed model history");
                        bool converged=measured.receiver_mse<=protocol.teacher_receiver_mse_max&&measured.edge_mse<=protocol.teacher_edge_mse_max;
                        Write(folder,"teacher",first);Write(folder,"teacher_check",last);
                        File.WriteAllText(folder+"/frame.json",JsonUtility.ToJson(new FrameRecord{case_id=index,frame=frame,width=target.width,height=target.height,stationary=stationary,reference_converged=converged,teacher_samples=samples,teacher_check_samples=samples*2,attempts=attempts.ToArray(),surfaces=scene.Surfaces.Length},true));
                        count++;if(!converged)unconverged++;Debug.Log("ASSET_CAPTURE case="+index+" frame="+frame+" static="+stationary+" converged="+converged);
                    }
                }
            }
            File.WriteAllText(output+"/complete.json",JsonUtility.ToJson(new Complete{complete=true,limited=cases!=protocol.cases.Length||frames!=protocol.dynamic_frames,frames=count,cases=cases,unconverged=unconverged,scope="Current UPM inference with a separate numerical teacher camera; capture completion is not a quality pass"},true));Application.Quit(0);
        }
        void Teacher(int count,float[] guideValues)
        {
            var pipeline=demo.pipeline;var sun=demo.sun;var rotation=sun.transform.rotation;
            int atlas=pipeline.mainLightShadowmapResolution;float depth=pipeline.shadowDepthBias,normal=pipeline.shadowNormalBias;
            pipeline.mainLightShadowmapResolution=8192;pipeline.shadowDepthBias=.02f;pipeline.shadowNormalBias=.05f;Shader.SetGlobalInt("_NSStudyMode",0);Shader.SetGlobalInt("_NSStudyDebug",1);
            var direction=-(rotation*Vector3.forward);var tangent=Vector3.Cross(direction,Vector3.up).normalized;var bitangent=Vector3.Cross(direction,tangent).normalized;
            var samples=ReferenceDiskSampler.Generate(guideValues,referenceView.worldToCameraMatrix.MultiplyVector(direction).normalized,referenceView.worldToCameraMatrix.MultiplyVector(tangent).normalized,referenceView.worldToCameraMatrix.MultiplyVector(bitangent).normalized,Mathf.Tan(protocol.cases[caseIndex].radius*Mathf.Deg2Rad),count);
            accumulator.SetInts("_Size",target.width,target.height);accumulator.SetInt("_SampleCount",count);accumulator.SetInt("_CosineWeighted",1);float weight=0;
            foreach(int kernel in new[]{0,1}){accumulator.SetTexture(kernel,"_UniformSum",uniformSum);accumulator.SetTexture(kernel,"_Sum",sum);accumulator.SetTexture(kernel,"_Denominator",denominator);}accumulator.SetTexture(0,"_Guide",guide);accumulator.SetTexture(0,"_Sample",target);
            try
            {
                for(int i=0;i<count;i++){var sample=samples[i];weight+=sample.importance;var light=(direction+sample.point.x*tangent+sample.point.y*bitangent).normalized;sun.transform.rotation=Quaternion.LookRotation(-light,Vector3.up);referenceView.Render();accumulator.SetFloat("_SampleImportance",sample.importance);accumulator.SetVector("_DirectionVS",referenceView.worldToCameraMatrix.MultiplyVector(light).normalized);accumulator.SetInt("_SampleIndex",i);accumulator.Dispatch(0,(target.width+7)/8,(target.height+7)/8,1);}
                accumulator.SetFloat("_UniformWeightSum",weight);accumulator.Dispatch(1,(target.width+7)/8,(target.height+7)/8,1);
            }finally{sun.transform.rotation=rotation;pipeline.mainLightShadowmapResolution=atlas;pipeline.shadowDepthBias=depth;pipeline.shadowNormalBias=normal;}
        }
        void ReleaseTargets(){if(view!=null)view.targetTexture=null;if(referenceView!=null)referenceView.targetTexture=null;foreach(var texture in new[]{target,sum,guide,denominator,uniformSum})if(texture!=null){texture.Release();Destroy(texture);}}
        void Fail(Exception error){Debug.LogException(error);if(output!=null&&Directory.Exists(output))File.WriteAllText(output+"/failure.txt",error.ToString());Application.Quit(1);}
        void OnDestroy(){DisposePresented();scene?.Dispose();ReleaseTargets();if(referenceView!=null)Destroy(referenceView.gameObject);if(diagnostic!=null)Destroy(diagnostic);}
    }
}
