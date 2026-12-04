using System;
using UnityEngine;
namespace NeuralShadow.Capture
{
    public static class CaptureArguments
    {
        public static string Arg(string key,string fallback=null)
        {
            var args=Environment.GetCommandLineArgs();int index=Array.IndexOf(args,key);
            if(index<0)return fallback;
            if(index+1>=args.Length||args[index+1].StartsWith("-"))return "true";
            return args[index+1];
        }
        public static void Configure(string method,BackboneCaptureCamera camera,Light sun)
        {
            bool low=method=="v3"||method=="low8"||method=="low32";
            camera.enableNeural=low;camera.bypassNetwork=low&&method!="v3";
            sun.shadows=LightShadows.Hard;
            Shader.SetGlobalInt("_NSStudyMode",low?5:method.StartsWith("pcss")?2:0);
            Shader.SetGlobalInt("_NSStudySamples",method=="low32"?32:method.StartsWith("pcss")?int.Parse(method.Substring(4)):8);
            Shader.SetGlobalInt("_SparseGeometryAwareUpsample",1);
            Shader.SetGlobalInt("_CaptureContactMode",0);
        }
    }
}
