using System.Collections;
using NUnit.Framework;
using NeuralShadow.Capture;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.TestTools;

namespace NeuralShadow.Tests.EditMode
{
    public sealed class NativeGpuTimerTests
    {
        // 验证真实 D3D11 时间戳查询返回有限且有序的测量值。
        [UnityTest]
        public IEnumerator RealD3D11QueriesProduceFiniteOrderedMeasurements()
        {
            Assert.That(SystemInfo.graphicsDeviceType,Is.EqualTo(GraphicsDeviceType.Direct3D11));
            var target=new RenderTexture(1024,1024,0,RenderTextureFormat.ARGB32);target.Create();
            var begin=new CommandBuffer();var end=new CommandBuffer();var work=new CommandBuffer();
            CameraGpuTimer.Record(begin,end,20);
            work.Blit(Texture2D.whiteTexture,target);
            int count=0;int lastOrdinal=0;
            try
            {
                for(int frame=0;frame<40 && count<3;frame++)
                {
                    Graphics.ExecuteCommandBuffer(begin);Graphics.ExecuteCommandBuffer(work);Graphics.ExecuteCommandBuffer(end);
                    yield return null;
                    while(CameraGpuTimer.Read(out int phase,out int ordinal,out double ms))
                    {
                        if(phase!=20)continue;
                        Assert.That(ms,Is.GreaterThan(0).And.LessThan(1000));
                        Assert.That(ordinal,Is.GreaterThan(lastOrdinal));lastOrdinal=ordinal;count++;
                    }
                }
                Assert.That(count,Is.GreaterThanOrEqualTo(3),"GPU timestamp query queue never completed");
            }
            finally{begin.Dispose();end.Dispose();work.Dispose();target.Release();Object.DestroyImmediate(target);}
        }
    }
}
