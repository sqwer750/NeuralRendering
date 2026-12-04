using System;
using System.IO;
using NUnit.Framework;
using NeuralShadow.V14;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace NeuralShadow.Tests.EditMode.Deployment
{
    public sealed class FrozenBackboneGpuTests
    {
        [Serializable] sealed class Case {public int width,height;public float atol,rtol;}
        static readonly string ReceiptDirectory="../neural_shadow/artifacts/v14/v3_gpu_"+DateTime.UtcNow.ToString("yyyyMMdd_HHmmss");
        // 验证纹理经 GPU 模型再写回纹理的完整路径与冻结 PyTorch 结果一致。
        [TestCase("validation_64x48",true)]
        [TestCase("odd_83x45",true)]
        [TestCase("lit_64x48",true)]
        [TestCase("native_960x540",true)]
        public void TextureToGpuModelToTextureMatchesFrozenTorch(string name,bool useCompute)=>Check(name,useCompute,false);
        // 验证半精度中间资源的误差有界且使用后能释放。
        [TestCase("validation_64x48")]
        [TestCase("odd_83x45")]
        [TestCase("lit_64x48")]
        [TestCase("native_960x540")]
        public void HalfIntermediateExperimentStaysBoundedAndReleasesMemory(string name)=>Check(name,true,true);
        // 运行指定配置的 GPU 推理，并将结果与参考数据比较。
        void Check(string name,bool useCompute,bool halfPrecision)
        {
            string directory="../neural_shadow/models/v3_backbone/golden/"+name;
            var c=JsonUtility.FromJson<Case>(File.ReadAllText(directory+"/case.json"));
            var s=Target(c,false);var a=Target(c,false);var output=Target(c,true);var cmd=new CommandBuffer();var previous=RenderTexture.active;
            try
            {
                Upload(s,Read(directory+"/spatial.bytes"));Upload(a,Read(directory+"/auxiliary.bytes"));var light=Read(directory+"/light.bytes");
                using(var runner=new FrozenSpatialInference(AssetDatabase.LoadAssetAtPath<ComputeShader>("Packages/com.portfolio.neural-shadow/Runtime/Shaders/SparseV3Network.compute"),halfPrecision))
                {
                    runner.Schedule(cmd,s,a,output,new Vector4(light[0],light[1],light[2],light[3]));Graphics.ExecuteCommandBuffer(cmd);
                    var readback=new Texture2D(c.width,c.height,TextureFormat.RFloat,false,true);
                    try
                    {
                        RenderTexture.active=output;readback.ReadPixels(new Rect(0,0,c.width,c.height),0,0);readback.Apply();
                        var actual=readback.GetPixelData<float>(0);var expected=Read(directory+"/expected.bytes");float maximum=0;int errors=0;
                        for(int y=0;y<c.height;y++)for(int x=0;x<c.width;x++)
                        {
                            float p=actual[(c.height-1-y)*c.width+x],e=expected[y*c.width+x],delta=Mathf.Abs(p-e);maximum=Mathf.Max(maximum,delta);
                            if(float.IsNaN(p)||float.IsInfinity(p)||delta>(halfPrecision?.002f:c.atol+c.rtol*Mathf.Abs(e)))errors++;
                        }
                        Directory.CreateDirectory(ReceiptDirectory);File.WriteAllText(ReceiptDirectory+"/"+name+(halfPrecision?"_half":useCompute?"_compute":"_onnx")+".json","{\"case\":\""+name+"\",\"maximum_absolute_error\":"+maximum.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+",\"violations\":"+errors+"}");
                        Assert.That(errors,Is.Zero,"Sparse GPU parity error, max="+maximum);
                        if(halfPrecision)
                        {
                            var compute=runner;
                            Assert.That(compute.Bytes,Is.EqualTo(8L*((c.width+6L)*(c.height+6L)+(c.width+2L)*(c.height+2L))));
                            compute.Dispose();Assert.That(compute.Bytes,Is.Zero);
                        }
                    }
                    finally{UnityEngine.Object.DestroyImmediate(readback);}
                }
            }
            finally{RenderTexture.active=previous;cmd.Dispose();foreach(var t in new[]{s,a,output}){t.Release();UnityEngine.Object.DestroyImmediate(t);}}
        }
        // 按指定尺寸和格式创建渲染目标。
        static RenderTexture Target(Case c,bool output){var t=new RenderTexture(c.width,c.height,0,output?RenderTextureFormat.RFloat:RenderTextureFormat.ARGBFloat,RenderTextureReadWrite.Linear){enableRandomWrite=output};t.Create();return t;}
        // 读取二进制数据并还原为浮点数组。
        static float[] Read(string path){var bytes=File.ReadAllBytes(path);var values=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,values,0,bytes.Length);return values;}
        // 将浮点输入按纹理通道布局上传到 GPU，供一致性验证使用。
        static void Upload(RenderTexture target,float[] values)
        {
            int w=target.width,h=target.height,n=w*h;var texture=new Texture2D(w,h,TextureFormat.RGBAFloat,false,true);var pixels=new Color[n];
            for(int y=0;y<h;y++)for(int x=0;x<w;x++){int p=y*w+x;pixels[(h-1-y)*w+x]=new Color(values[p],values[n+p],values[2*n+p],values[3*n+p]);}
            texture.SetPixels(pixels);texture.Apply();Graphics.Blit(texture,target);UnityEngine.Object.DestroyImmediate(texture);
        }
    }
}
