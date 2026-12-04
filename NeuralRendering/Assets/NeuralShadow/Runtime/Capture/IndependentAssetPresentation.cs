using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;
using NeuralShadow.V14;

namespace NeuralShadow.Capture
{
    public sealed partial class IndependentAssetCapture
    {
        [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr handle);
        [DllImport("user32.dll")] static extern bool IsIconic(IntPtr handle);
        [DllImport("kernel32.dll")] static extern bool QueryPerformanceCounter(out long value);
        [DllImport("kernel32.dll")] static extern bool QueryPerformanceFrequency(out long value);
        [Serializable] public sealed class EngineTiming
        {public ulong start,present,complete;public double cpu_ms,gpu_ms,main_ms,render_ms,present_wait_ms;}
        [Serializable] public sealed class PresentedResult
        {
            public int case_id,width,height,rendered_frames,model_frames,missing_gpu_frames;
            public string method;public bool collection_valid,window_visible,window_minimized;
            public double[] camera_gpu_ms;public EngineTiming[] frames;
        }
        [Serializable] public sealed class PresentedReport
        {public string scope,gpu,unity;public bool collection_valid;public PresentedResult[] results;}
        CommandBuffer timerBegin,timerEnd;
        readonly FrameTiming[] timingBuffer=new FrameTiming[32];
        readonly Dictionary<ulong,EngineTiming> engineTimes=new Dictionary<ulong,EngineTiming>();
        readonly HashSet<int> measuredOrdinals=new HashSet<int>();readonly List<double> cameraTimes=new List<double>();
        int phase,timerOrdinal,renderedInPhase;bool timerActive;ulong measuredStart,measuredEnd;
        static ulong Tick(){if(!QueryPerformanceCounter(out long value))throw new InvalidOperationException("QPC unavailable");return (ulong)value;}
        void BeginPresented(ScriptableRenderContext context,Camera camera)
        {if(!timerActive||camera!=view)return;timerOrdinal++;renderedInPhase++;ulong now=Tick();if(now>=measuredStart&&now<measuredEnd)measuredOrdinals.Add(timerOrdinal);Graphics.ExecuteCommandBuffer(timerBegin);}
        void EndPresented(ScriptableRenderContext context,Camera camera){if(timerActive&&camera==view)Graphics.ExecuteCommandBuffer(timerEnd);}
        void CollectPresented()
        {
            FrameTimingManager.CaptureFrameTimings();uint count=FrameTimingManager.GetLatestTimings((uint)timingBuffer.Length,timingBuffer);
            for(int i=0;i<count;i++)
            {
                var timing=timingBuffer[i];if(timing.frameStartTimestamp<measuredStart||timing.frameStartTimestamp>=measuredEnd)continue;
                if(engineTimes.TryGetValue(timing.frameStartTimestamp,out var previous)&&previous.gpu_ms>0&&timing.gpuFrameTime<=0)continue;
                engineTimes[timing.frameStartTimestamp]=new EngineTiming{start=timing.frameStartTimestamp,present=timing.cpuTimePresentCalled,complete=timing.cpuTimeFrameComplete,cpu_ms=timing.cpuFrameTime,gpu_ms=timing.gpuFrameTime,main_ms=timing.cpuMainThreadFrameTime,render_ms=timing.cpuRenderThreadFrameTime,present_wait_ms=timing.cpuMainThreadPresentWaitTime};
            }
            while(CameraGpuTimer.Read(out int measuredPhase,out int ordinal,out double milliseconds))if(measuredPhase==phase&&measuredOrdinals.Contains(ordinal)&&milliseconds>0&&double.IsFinite(milliseconds))cameraTimes.Add(milliseconds);
        }
        IEnumerator Presented()
        {
            // This path must run as a normal visible player. Occluded/minimized windows fail collection.
            Screen.SetResolution(protocol.static_width,protocol.static_height,FullScreenMode.Windowed);yield return null;yield return null;
            ulong frequency=FrameTimingManager.GetCpuTimerFrequency();if(!QueryPerformanceFrequency(out long nativeFrequency)||frequency==0||frequency!=(ulong)nativeFrequency)throw new InvalidOperationException("Cannot align frame timestamps to QPC");
            timerBegin=new CommandBuffer();timerEnd=new CommandBuffer();RenderPipelineManager.beginCameraRendering+=BeginPresented;RenderPipelineManager.endCameraRendering+=EndPresented;
            var reports=new List<PresentedResult>();
            // Current deployment comparison: original URP cascades versus the selected V14 model.
            for(int index=0;index<protocol.cases.Length;index++)foreach(bool neural in new[]{false,true})
            {
                view.enabled=false;timerActive=false;CreateCase(index);demo.settings.mode=neural?ShadowMode.V14:ShadowMode.SystemCascades;
                phase++;timerOrdinal=renderedInPhase=0;measuredOrdinals.Clear();cameraTimes.Clear();engineTimes.Clear();CameraGpuTimer.Record(timerBegin,timerEnd,phase);
                double start=Time.realtimeSinceStartupAsDouble;measuredStart=Tick()+(ulong)(protocol.presentation_warm_seconds*frequency);measuredEnd=measuredStart+(ulong)(protocol.presentation_measure_seconds*frequency);
                int before=demo.feature.ScheduledFrames;float prior=0;bool visible=true,minimized=false;timerActive=true;view.enabled=true;
                while(Tick()<measuredEnd)
                {
                    float frame=(float)((Time.realtimeSinceStartupAsDouble-start)*30%protocol.dynamic_frames);if(frame<prior)demo.settings.ResetHistory();prior=frame;scene.Apply(frame);CollectPresented();
                    if(Tick()>=measuredStart){var process=System.Diagnostics.Process.GetCurrentProcess();process.Refresh();visible&=IsWindowVisible(process.MainWindowHandle);minimized|=IsIconic(process.MainWindowHandle);}yield return null;
                }
                timerActive=false;view.enabled=false;int modelFrames=demo.feature.ScheduledFrames-before;
                double drain=Time.realtimeSinceStartupAsDouble+.3;while(Time.realtimeSinceStartupAsDouble<drain){CollectPresented();yield return null;}
                var frames=engineTimes.OrderBy(item=>item.Key).Select(item=>item.Value).ToArray();
                bool valid=Screen.width==protocol.static_width&&Screen.height==protocol.static_height&&visible&&!minimized&&frames.Count(item=>item.cpu_ms>0&&item.gpu_ms>0&&item.present>0)>=240&&cameraTimes.Count>=240&&(neural?modelFrames==renderedInPhase:modelFrames==0);
                var result=new PresentedResult{case_id=index,method=neural?"V14":"SystemCascades",width=Screen.width,height=Screen.height,rendered_frames=renderedInPhase,model_frames=modelFrames,collection_valid=valid,window_visible=visible,window_minimized=minimized,missing_gpu_frames=frames.Count(item=>item.gpu_ms<=0),camera_gpu_ms=cameraTimes.ToArray(),frames=frames};reports.Add(result);File.WriteAllText(output+"/c"+index+"_"+result.method+".json",JsonUtility.ToJson(result,true));
            }
            bool complete=reports.All(result=>result.collection_valid);
            File.WriteAllText(output+"/report.json",JsonUtility.ToJson(new PresentedReport{collection_valid=complete,gpu=SystemInfo.graphicsDeviceName,unity=Application.unityVersion,scope="Current system/V14 camera GPU intervals and engine frames; 1s warmup + 4s measurement. Present-call cadence is not display completion. Collection validity is not a performance-budget pass.",results=reports.ToArray()},true));Application.Quit(complete?0:1);
        }
        void DisposePresented(){RenderPipelineManager.beginCameraRendering-=BeginPresented;RenderPipelineManager.endCameraRendering-=EndPresented;timerBegin?.Dispose();timerEnd?.Dispose();}
    }
}
