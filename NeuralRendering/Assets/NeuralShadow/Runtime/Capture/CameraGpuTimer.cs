using System;
using System.Runtime.InteropServices;
using UnityEngine.Rendering;

namespace NeuralShadow.Capture
{
    // The native implementation uses D3D11 timestamp/disjoint queries without texture readback.
    public static class CameraGpuTimer
    {
        [DllImport("NeuralShadowGpuTimer",CallingConvention=CallingConvention.StdCall)] static extern IntPtr GetGpuTimerEvent();
        [DllImport("NeuralShadowGpuTimer",CallingConvention=CallingConvention.StdCall)] static extern int ReadGpuTimer(out int phase,out int ordinal,out double milliseconds);
        public static void Record(CommandBuffer begin,CommandBuffer end,int phase)
        {begin.Clear();end.Clear();var callback=GetGpuTimerEvent();begin.IssuePluginEvent(callback,phase*2);end.IssuePluginEvent(callback,phase*2+1);}
        public static bool Read(out int phase,out int ordinal,out double milliseconds)=>ReadGpuTimer(out phase,out ordinal,out milliseconds)!=0;
    }
}
