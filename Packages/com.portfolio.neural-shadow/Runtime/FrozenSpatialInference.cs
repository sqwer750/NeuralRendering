using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace NeuralShadow.V14
{
    // 采用与冻结 V3 主干相同的 FP32 张量布局、填充方式和调度方式。
    public sealed class FrozenSpatialInference : IDisposable
    {
        readonly ComputeShader shader;
        readonly int entry,hidden,output;
        RenderTexture h0,h1;
        int width,height;
        readonly bool halfHiddenStorage;
        // 统计当前相机状态的推理缓冲与纹理占用字节数。
        public long Bytes=>h0==null?0:(halfHiddenStorage?8L:16L)*((long)h0.width*h0.height+(long)h1.width*h1.height);
        // 保存计算着色器并查找推理内核，供后续命令缓冲区调度使用。
        public FrozenSpatialInference(ComputeShader shader,bool halfHiddenStorage=false)
        {
            this.shader=shader?shader:throw new ArgumentNullException(nameof(shader));
            this.halfHiddenStorage=halfHiddenStorage;
            entry=shader.FindKernel("Entry");hidden=shader.FindKernel("Hidden");output=shader.FindKernel("Output");
        }
        // 按指定尺寸和格式创建渲染目标。
        RenderTexture Target(int w,int h)
        {
            var t=new RenderTexture(w,h,0,halfHiddenStorage?RenderTextureFormat.ARGBHalf:RenderTextureFormat.ARGBFloat,RenderTextureReadWrite.Linear){enableRandomWrite=true,name="NSV14.SpatialHidden"};
            if(!t.Create())throw new InvalidOperationException("V3 allocation failed");return t;
        }
        // 绑定空间、辅助和光照输入，依次调度网络各层并把结果写入阴影纹理。
        public void Schedule(CommandBuffer cmd,RenderTexture spatial,RenderTexture aux,RenderTexture result,Vector4 light)
        {
            if(width!=spatial.width||height!=spatial.height){Dispose();width=spatial.width;height=spatial.height;h0=Target(width+6,height+6);h1=Target(width+2,height+2);}
            cmd.SetComputeIntParams(shader,"_Size",width,height);cmd.SetComputeVectorParam(shader,"_LightVector",light);
            // 集中绑定本次内核使用的 GPU 资源与参数。
            cmd.SetComputeTextureParam(shader,entry,"_Spatial",spatial);cmd.SetComputeTextureParam(shader,entry,"_Aux",aux);cmd.SetComputeTextureParam(shader,entry,"_Hidden0",h0);
            cmd.SetComputeTextureParam(shader,hidden,"_Hidden0",h0);cmd.SetComputeTextureParam(shader,hidden,"_Hidden1",h1);
            cmd.SetComputeTextureParam(shader,output,"_Spatial",spatial);cmd.SetComputeTextureParam(shader,output,"_Hidden1",h1);cmd.SetComputeTextureParam(shader,output,"_Result",result);
            cmd.DispatchCompute(shader,entry,(width+13)/8,(height+13)/8,1);
            cmd.DispatchCompute(shader,hidden,(width+9)/8,(height+9)/8,1);
            cmd.DispatchCompute(shader,output,(width+7)/8,(height+7)/8,1);
        }
        // 释放本对象持有的渲染、推理或临时资源。
        public void Dispose(){foreach(var t in new[]{h0,h1})if(t!=null){t.Release();CoreUtils.Destroy(t);}h0=h1=null;width=height=0;}
    }
}
