using System;
using UnityEngine;
using UnityEngine.Rendering;

namespace NeuralShadow.V14
{
    public sealed class V14CompactInference:IDisposable
    {
        readonly ComputeShader shader;readonly int fuse,classify,gate;
        GraphicsBuffer current,previous;int width,height;bool initialized;
        // 返回已分配缓冲区占用的字节数。
        public long AllocatedBufferBytes=>current==null?0:80L*width*height;
        // 保存计算着色器并查找推理内核，供后续命令缓冲区调度使用。
        public V14CompactInference(ComputeShader value){if(value==null)throw new ArgumentNullException(nameof(value));shader=value;fuse=shader.FindKernel("Fuse");classify=shader.FindKernel("Classify");gate=shader.FindKernel("GateClassic");}
        // 将历史标记为无效，使下一次推理从当前帧重新开始。
        public void ResetHistory(){initialized=false;}
        // 校验输入尺寸，按分辨率重建历史双缓冲，并绑定几何、运动与重置参数。
        void Setup(CommandBuffer cmd,int kernel,RenderTexture inputs,RenderTexture geometry,RenderTexture motion,bool reset,bool flipY)
        {
            // 输入尺寸限定为 2～4096，几何与运动纹理必须同尺寸；分辨率变化时重建历史资源。
            int w=inputs.width,h=inputs.height;if(w<2||h<2||w>4096||h>4096)throw new ArgumentOutOfRangeException("V14 compact size");
            foreach(var t in new[]{geometry,motion})if(t==null||t.width!=w||t.height!=h)throw new ArgumentException("V14 compact input size mismatch");
            if(current==null||w!=width||h!=height)
            {
                Dispose();width=w;height=h;
                // 每像素状态为 40 字节，双缓冲共 80 字节；任一分配失败都释放已创建资源。
                try{current=new GraphicsBuffer(GraphicsBuffer.Target.Structured,w*h,40);previous=new GraphicsBuffer(GraphicsBuffer.Target.Structured,w*h,40);}catch{Dispose();throw;}
            }
            // 统一绑定尺寸、纵轴方向和上一帧输入；显式重置或首次运行时禁止读取旧历史。
            cmd.SetComputeIntParam(shader,"_Width",w);cmd.SetComputeIntParam(shader,"_Height",h);cmd.SetComputeIntParam(shader,"_Reset",reset||!initialized?1:0);cmd.SetComputeIntParam(shader,"_FlipY",flipY?1:0);
            cmd.SetComputeTextureParam(shader,kernel,"_Inputs",inputs);cmd.SetComputeTextureParam(shader,kernel,"_Geometry",geometry);cmd.SetComputeTextureParam(shader,kernel,"_Motion",motion);cmd.SetComputeBufferParam(shader,kernel,"_Previous",previous);
        }
        // 绑定当前帧输入并调度分类内核，生成历史支持与经典阴影回退标记。
        public void Classify(CommandBuffer cmd,RenderTexture inputs,RenderTexture geometry,RenderTexture motion,RenderTexture support,bool reset=false,bool flipY=true)
        {
            if(support.width!=inputs.width||support.height!=inputs.height)throw new ArgumentException("Support size mismatch");
            // 以 8×8 线程组向上取整覆盖图像；内核负责排除超出分辨率的线程。
            Setup(cmd,classify,inputs,geometry,motion,reset,flipY);cmd.SetComputeTextureParam(shader,classify,"_Support",support);cmd.DispatchCompute(shader,classify,(width+7)/8,(height+7)/8,1);
        }
        // 按分类支持纹理屏蔽无贡献的经典阴影输入，供固定数据验证使用。
        public void GateClassicFixture(CommandBuffer cmd,RenderTexture source,RenderTexture support,RenderTexture target)
        {cmd.SetComputeTextureParam(shader,gate,"_Classic",source);cmd.SetComputeTextureParam(shader,gate,"_Support",support);cmd.SetComputeTextureParam(shader,gate,"_GatedClassic",target);cmd.DispatchCompute(shader,gate,(width+7)/8,(height+7)/8,1);}
        // 检查输入输出尺寸并调度紧凑融合内核，随后交换当前与历史缓冲并标记历史有效。
        public void Schedule(CommandBuffer cmd,RenderTexture inputs,RenderTexture geometry,RenderTexture motion,RenderTexture classic,RenderTexture output,RenderTexture diagnostic,bool reset=false,bool flipY=true,bool writeDiagnostics=false)
        {
            foreach(var t in new[]{classic,output})if(t==null||t.width!=inputs.width||t.height!=inputs.height)throw new ArgumentException("V14 compact output size mismatch");
            if(diagnostic==null||writeDiagnostics&&(diagnostic.width!=inputs.width||diagnostic.height!=inputs.height))throw new ArgumentException("Diagnostic size mismatch");
            Setup(cmd,fuse,inputs,geometry,motion,reset,flipY);cmd.SetComputeIntParam(shader,"_WriteDiagnostics",writeDiagnostics?1:0);
            cmd.SetComputeBufferParam(shader,fuse,"_Current",current);cmd.SetComputeTextureParam(shader,fuse,"_Classic",classic);cmd.SetComputeTextureParam(shader,fuse,"_Output",output);cmd.SetComputeTextureParam(shader,fuse,"_Diagnostic",diagnostic);
            // 记录融合调度后交换引用，使本帧写入缓冲成为下一帧的只读历史。
            cmd.DispatchCompute(shader,fuse,(width+7)/8,(height+7)/8,1);(previous,current)=(current,previous);initialized=true;
        }
        // 释放本对象持有的渲染、推理或临时资源。
        public void Dispose(){current?.Dispose();previous?.Dispose();current=previous=null;width=height=0;initialized=false;}
    }
}
