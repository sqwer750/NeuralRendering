using System;
using System.IO;
using NUnit.Framework;
using NeuralShadow.V14;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace NeuralShadow.Tests.EditMode.Deployment
{
    public sealed class V14CompactGpuTests
    {
        [Serializable] public sealed class Frame { public string path;public bool reset; }
        [Serializable] public sealed class Case { public string name;public int width,height;public Frame[] frames;public float atol,rtol; }
        [Serializable] public sealed class Manifest { public Case[] cases;public string baseline_sha256; }
        [Serializable] public sealed class Result { public string name;public bool flip,local;public int pixels,violations,flagViolations;public float maximum;public long finalBufferBytes; }
        const string Root="../neural_shadow/datasets/v14/gpu_fixtures";
        // 验证完整 GPU 算子与 Python 参考一致，并释放历史缓冲。
        [TestCase(false,false)] [TestCase(true,false)] [TestCase(false,true)] [TestCase(true,true)]
        public void CompleteOperatorMatchesPythonAndReleasesHistory(bool flip,bool local)
        {
            var manifest=JsonUtility.FromJson<Manifest>(File.ReadAllText(Root+"/fixtures.json"));
            var shader=AssetDatabase.LoadAssetAtPath<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14Compact.compute");
            using(var runner=new V14CompactInference(shader))
            foreach(var c in manifest.cases)
            {
                runner.ResetHistory();
                var inputs=new RenderTexture[4];var channels=new[]{4,4,4,1};
                var names=new[]{"packed","geometry","motion","pcss32"};
                var output=Target(c.width,c.height,1,true);var diagnostic=Target(c.width,c.height,4,true);
                var gated=Target(c.width,c.height,1,true);var support=new RenderTexture(c.width,c.height,0){graphicsFormat=UnityEngine.Experimental.Rendering.GraphicsFormat.R32_UInt,enableRandomWrite=true};support.Create();
                using(var cmd=new CommandBuffer())
                try
                {
                    for(int k=0;k<inputs.Length;k++)inputs[k]=Target(c.width,c.height,channels[k],false);
                    var result=new Result{name=c.name,flip=flip,local=local};
                    foreach(var frame in c.frames)
                    {
                        string directory=Root+"/"+frame.path;
                        var native=Read(directory+"/native_spatial.bytes");var v3=Read(directory+"/v3.bytes");var coverage=Read(directory+"/resolve_weights.bytes");var mask=Read(directory+"/mask.bytes");var packed=new float[native.Length];
                        for(int i=0;i<mask.Length;i++){packed[4*i]=native[4*i];packed[4*i+1]=v3[i];packed[4*i+2]=coverage[4*i]+coverage[4*i+1]+coverage[4*i+2]+coverage[4*i+3];packed[4*i+3]=mask[i];}
                        Upload(inputs[0],packed,4,flip);for(int k=1;k<inputs.Length;k++)Upload(inputs[k],Read(directory+"/"+names[k]+".bytes"),channels[k],flip);
                        cmd.Clear();
                        if(local){runner.Classify(cmd,inputs[0],inputs[1],inputs[2],support,frame.reset,flip);runner.GateClassicFixture(cmd,inputs[3],support,gated);}
                        runner.Schedule(cmd,inputs[0],inputs[1],inputs[2],local?gated:inputs[3],output,diagnostic,frame.reset,flip,true);
                        Assert.That(runner.AllocatedBufferBytes,Is.EqualTo(80L*c.width*c.height));
                        Graphics.ExecuteCommandBuffer(cmd);
                        var read=AsyncGPUReadback.Request(output,0);read.WaitForCompletion();Assert.That(read.hasError,Is.False);
                        var flags=AsyncGPUReadback.Request(diagnostic,0);flags.WaitForCompletion();Assert.That(flags.hasError,Is.False);
                        var actual=read.GetData<float>();var actualFlags=flags.GetData<float>();
                        var expected=Read(directory+"/expected.bytes");var expectedFlags=Read(directory+"/flags.bytes");
                        for(int y=0;y<c.height;y++)for(int x=0;x<c.width;x++)
                        {
                            int p=y*c.width+x,g=(flip?c.height-1-y:y)*c.width+x;
                            float delta=Mathf.Abs(actual[g]-expected[p]);result.maximum=Mathf.Max(result.maximum,delta);result.pixels++;
                            if(float.IsNaN(actual[g])||float.IsInfinity(actual[g])||delta>c.atol+c.rtol*Mathf.Abs(expected[p]))result.violations++;
                            if(actualFlags[g*4]!=expectedFlags[p*2]||actualFlags[g*4+1]!=expectedFlags[p*2+1])result.flagViolations++;
                        }
                    }
                    runner.Dispose();result.finalBufferBytes=runner.AllocatedBufferBytes;
                    string receipt=Environment.GetEnvironmentVariable("V14_COMPACT_PARITY")??"../neural_shadow/artifacts/runtime/v14_compact_parity001";Directory.CreateDirectory(receipt);
                    File.WriteAllText(receipt+"/"+c.name+(flip?"_flip":"_raw")+(local?"_local":"_full")+".json",JsonUtility.ToJson(result,true));
                    Assert.That(result.violations,Is.Zero,c.name+" max="+result.maximum);
                    Assert.That(result.flagViolations,Is.Zero,c.name+" support flags differ");
                    Assert.That(result.finalBufferBytes,Is.Zero);
                }
                finally { foreach(var t in inputs)Release(t);Release(output);Release(diagnostic);Release(gated);Release(support); }
            }
        }
        // 按指定尺寸和格式创建渲染目标。
        static RenderTexture Target(int w,int h,int channels,bool write)
        {var t=new RenderTexture(w,h,0,channels==1?RenderTextureFormat.RFloat:RenderTextureFormat.ARGBFloat,RenderTextureReadWrite.Linear){enableRandomWrite=write,filterMode=FilterMode.Point};t.Create();return t;}
        // 释放当前分配的资源，供销毁或重新初始化使用。
        static void Release(RenderTexture t){if(t==null)return;t.Release();UnityEngine.Object.DestroyImmediate(t);}
        // 读取二进制数据并还原为浮点数组。
        static float[] Read(string path){var bytes=File.ReadAllBytes(path);var a=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,a,0,bytes.Length);return a;}
        // 将浮点输入按纹理通道布局上传到 GPU，供一致性验证使用。
        static void Upload(RenderTexture target,float[] source,int channels,bool flip)
        {
            float[] data=source;
            if(flip){data=new float[source.Length];for(int y=0;y<target.height;y++)Array.Copy(source,y*target.width*channels,data,(target.height-1-y)*target.width*channels,target.width*channels);}
            var texture=new Texture2D(target.width,target.height,channels==1?TextureFormat.RFloat:TextureFormat.RGBAFloat,false,true);
            try {texture.SetPixelData(data,0);texture.Apply();Graphics.CopyTexture(texture,target);}
            finally {UnityEngine.Object.DestroyImmediate(texture);}
        }
    }
}
