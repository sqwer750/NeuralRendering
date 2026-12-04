Shader "Neural Shadow/Capture"
{
    Properties
    {
        _NSStudyReceiver("Study Receiver",Float)=1
        _BaseColor("Albedo",Color)=(0.75,0.78,0.8,1)
        _BaseMap("Albedo Texture",2D)="white" {}
        _Smoothness("Smoothness",Range(0,1))=0.3
        _Metallic("Metallic",Range(0,1))=0
        _Cull("Cull",Float)=2
        _Cutoff("Cutoff",Float)=0.5
        _BumpMap("Normal",2D)="bump" {}
        _BumpScale("Normal Scale",Float)=1
    }
    SubShader
    {
        Tags {"RenderPipeline"="UniversalPipeline" "RenderType"="Opaque" "Queue"="Geometry"}
        HLSLINCLUDE
        #include "Packages/com.unity.render-pipelines.universal/Shaders/LitInput.hlsl"
        #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
        float _NSStudyReceiver,_SparseRawBlocker;
        int _CaptureDiagnosticMode;float _ObjectId,_CaptureSkinned;float4x4 _CapturePreviousObject,_CapturePreviousView;float4 _CapturePreviousCamera;StructuredBuffer<float3> _CapturePreviousVertices;
        int _NSStudyMode,_NSStudyDebug,_CaptureContactMode;
        TEXTURE2D(_SparseShadowTexture);SAMPLER(sampler_SparseShadowTexture);float _SparseShadowActive;
        TEXTURE2D(_SparseSpatialTexture);TEXTURE2D(_SparseAuxTexture);float4 _SparseShadowSize;int _SparseGeometryAwareUpsample;
        #include "CapturePCSS.hlsl"
        struct Attributes {float4 positionOS:POSITION;float3 normalOS:NORMAL;float2 uv:TEXCOORD0;uint vertexID:SV_VertexID;};
        struct Varyings {float4 positionCS:SV_POSITION;float3 positionWS:TEXCOORD0;float3 normalWS:TEXCOORD1;float2 uv:TEXCOORD2;float3 previousWS:TEXCOORD3;};
        // 将顶点位置和法线变换到渲染所需空间，并向片元阶段传递插值数据。
        Varyings Vert(Attributes i)
        {
            Varyings o;
            o.positionWS=TransformObjectToWorld(i.positionOS.xyz);o.positionCS=TransformWorldToHClip(o.positionWS);
            o.normalWS=TransformObjectToWorldNormal(i.normalOS);o.uv=TRANSFORM_TEX(i.uv,_BaseMap);o.previousWS=_CaptureSkinned>.5?_CapturePreviousVertices[i.vertexID]:mul(_CapturePreviousObject,float4(i.positionOS.xyz,1)).xyz;return o;
        }
        // 将单位法线压缩为八面体编码的两个分量，供纹理通道存储。
        float2 OctEncode(float3 n)
        {
            n/=abs(n.x)+abs(n.y)+abs(n.z);
            float2 enc=n.xy;
            if(n.z<0) enc=(1-abs(enc.yx))*float2(enc.x>=0?1:-1,enc.y>=0?1:-1);
            return enc;
        }
        // 依据深度与法线筛选低分辨率邻居，重建当前表面的阴影值。
        float SparseResolvedValue(float2 uv,float3 ws,float3 normalWS,bool baseOnly)
        {
            if(_SparseGeometryAwareUpsample==0)return saturate(baseOnly?SAMPLE_TEXTURE2D_LOD(_SparseSpatialTexture,sampler_SparseShadowTexture,uv,0).r:SAMPLE_TEXTURE2D_LOD(_SparseShadowTexture,sampler_SparseShadowTexture,uv,0).r);
            float2 pixel=uv*_SparseShadowSize.xy-.5,basePixel=floor(pixel),fraction=frac(pixel);
            float depth=-TransformWorldToView(ws).z;
            float3 normalVS=normalize(TransformWorldToViewDir(normalWS));
            float sum=0,weight=0;
            [unroll] for(int y=0;y<2;y++)[unroll]for(int x=0;x<2;x++)
            {
                float2 q=clamp(basePixel+float2(x,y),0,_SparseShadowSize.xy-1);
                float2 sampleUV=(q+.5)*_SparseShadowSize.zw;
                float4 spatial=SAMPLE_TEXTURE2D_LOD(_SparseSpatialTexture,sampler_PointClamp,sampleUV,0);
                float4 aux=SAMPLE_TEXTURE2D_LOD(_SparseAuxTexture,sampler_PointClamp,sampleUV,0);
                float3 n=float3(spatial.zw,1-abs(spatial.z)-abs(spatial.w));
                if(n.z<0)n.xy=(1-abs(n.yx))*float2(n.x>=0?1:-1,n.y>=0?1:-1);
                float2 axis=lerp(1-fraction,fraction,float2(x,y));
                float accepted=(aux.w>.5 && abs(spatial.y*100-depth)<max(.03,.005*depth) && dot(normalize(n),normalVS)>.9)?1:0;
                float w=axis.x*axis.y*accepted;
                sum+=w*(baseOnly?spatial.x:SAMPLE_TEXTURE2D_LOD(_SparseShadowTexture,sampler_PointClamp,sampleUV,0).r);weight+=w;
            }
            if(weight<.001)return NSStudyPCSS(ws).x;
            return saturate(sum/weight);
        }
        // 需主动启用的第 1 至第 3 阶段空间实验；模式零保留冻结的 v3 行为。
        float SparseResolved(float2 uv,float3 ws,float3 normalWS)
        {
            float prediction=SparseResolvedValue(uv,ws,normalWS,false);
            if(_CaptureContactMode==0)return prediction;
            float3 native=NSStudyPCSSCount(ws,8);
            if(_CaptureContactMode==4)return lerp(prediction,NSStudyPCSSCount(ws,32).x,1-smoothstep(.05,.35,native.y));
            float coarse=SparseResolvedValue(uv,ws,normalWS,true);
            if(_CaptureContactMode==3)return saturate(native.x+(prediction-coarse)*smoothstep(.05,.35,native.y));
            return saturate(prediction+(native.x-coarse)*(_CaptureContactMode==1?.5:1));
        }
        // 计算四个稀疏邻居对当前表面的支持权重，用于覆盖率判断与诊断。
        float4 SparseResolveWeights(float2 uv,float3 ws,float3 normalWS)
        {

            float2 pixel=uv*_SparseShadowSize.xy-.5,basePixel=floor(pixel),fraction=frac(pixel);
            float depth=-TransformWorldToView(ws).z;
            float3 normalVS=normalize(TransformWorldToViewDir(normalWS));
            float4 weights=0;
            [unroll] for(int y=0;y<2;y++)[unroll]for(int x=0;x<2;x++)
            {
                float2 q=clamp(basePixel+float2(x,y),0,_SparseShadowSize.xy-1);
                float2 sampleUV=(q+.5)*_SparseShadowSize.zw;
                float4 spatial=SAMPLE_TEXTURE2D_LOD(_SparseSpatialTexture,sampler_PointClamp,sampleUV,0);
                float4 aux=SAMPLE_TEXTURE2D_LOD(_SparseAuxTexture,sampler_PointClamp,sampleUV,0);
                float3 n=float3(spatial.zw,1-abs(spatial.z)-abs(spatial.w));
                if(n.z<0)n.xy=(1-abs(n.yx))*float2(n.x>=0?1:-1,n.y>=0?1:-1);
                float2 axis=lerp(1-fraction,fraction,float2(x,y));
                float accepted=(aux.w>.5 && abs(spatial.y*100-depth)<max(.03,.005*depth) && dot(normalize(n),normalVS)>.9)?1:0;
                float w=axis.x*axis.y*accepted;
                weights[y*2+x]=w;
            }
            return weights;
        }
        ENDHLSL
        Pass
        {
            Name "ForwardLit"
            Tags {"LightMode"="UniversalForwardOnly"}
            Cull [_Cull] ZWrite On
            HLSLPROGRAM
            #pragma target 4.5
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            #include "../NeuralShadowLighting.hlsl"
            // 根据当前模式取得主光阴影，计算表面照明，并支持输出调试所需的中间数据。
            float4 Frag(Varyings i):SV_Target
            {
                if(_CaptureDiagnosticMode==4)return float4(i.positionWS,_ObjectId);
                if(_CaptureDiagnosticMode==1)return float4(normalize(i.normalWS),-TransformWorldToView(i.positionWS).z);
                if(_CaptureDiagnosticMode==0){float3 p=mul(_CapturePreviousView,float4(i.previousWS,1)).xyz;float z=-p.z;return float4(.5+.5*p.x/(z*_CapturePreviousCamera.x*_CapturePreviousCamera.y),.5-.5*p.y/(z*_CapturePreviousCamera.x),z,_ObjectId);}
                float3 n=normalize(i.normalWS),v=GetWorldSpaceNormalizeViewDir(i.positionWS);
                half3 albedo=_BaseColor.rgb*SAMPLE_TEXTURE2D(_BaseMap,sampler_BaseMap,i.uv).rgb;
                half alpha=1;BRDFData brdf;InitializeBRDFData(albedo,_Metallic,half3(0.04,0.04,0.04),_Smoothness,alpha,brdf);
                Light light=GetMainLight(TransformWorldToShadowCoord(i.positionWS),i.positionWS,half4(1,1,1,1));
                if(_NSStudyMode==2)light.shadowAttenuation=NSStudyPCSS(i.positionWS).x;
                if(_NSStudyMode==3 && _NSStudyReceiver>0.5)light=GetNeuralMainLight(i.positionWS,GetNormalizedScreenSpaceUV(i.positionCS));
                if(_NSStudyMode==4)light.shadowAttenuation=1;
                if(_NSStudyMode==5)
                {
                    if(_SparseShadowActive>0 && _NSStudyReceiver>0.5)light.shadowAttenuation=SparseResolved(GetNormalizedScreenSpaceUV(i.positionCS),i.positionWS,n);
                    else light.shadowAttenuation=NSStudyPCSS(i.positionWS).x;
                }
                if(_NSStudyDebug==8)return SparseResolveWeights(GetNormalizedScreenSpaceUV(i.positionCS),i.positionWS,n);
                if(_NSStudyDebug==1)return light.shadowAttenuation.xxxx;
                if(_NSStudyDebug==2)return float4(-TransformWorldToView(i.positionWS).z,0,0,1);
                if(_NSStudyDebug==3)return float4(TransformWorldToViewNormal(n,true),1);
                if(_NSStudyDebug==4)return float4(_NSStudyReceiver,0,0,1);
                if(_NSStudyDebug==5)return float4(NSStudyPCSS(i.positionWS),1);
                if(_NSStudyDebug==6)return float4(NSStudyPCSS(i.positionWS).x,saturate(-TransformWorldToView(i.positionWS).z/100),OctEncode(normalize(TransformWorldToViewDir(n))));
                if(_NSStudyDebug==7){float3 p=NSStudyPCSS(i.positionWS);return float4(saturate(p.y/4),p.z,_NSStudyRadiusDegrees*PI/180,_NSStudyReceiver);}
                half3 color=LightingPhysicallyBased(brdf,light,n,v)+SampleSH(n)*albedo;
                return half4(color,1);
            }
            ENDHLSL
        }
        Pass
        {
            Name "NeuralShadowInputs"
            Tags {"LightMode"="NeuralShadowInputs"}
            Cull [_Cull] ZWrite On ZTest LEqual
            HLSLPROGRAM
            #pragma target 4.5
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            #pragma vertex Vert
            #pragma fragment PackFrag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile_fragment _ _SHADOWS_SOFT _SHADOWS_SOFT_LOW _SHADOWS_SOFT_MEDIUM _SHADOWS_SOFT_HIGH
            // 将阴影、归一化深度和八面体法线打包成模型的空间输入。
            float4 PackFrag(Varyings i):SV_Target
            {
                if(_NSStudyReceiver<0.5)return 0;
                Light light=GetMainLight(TransformWorldToShadowCoord(i.positionWS),i.positionWS,half4(1,1,1,1));
                float depth=saturate(-TransformWorldToView(i.positionWS).z/100);
                float3 n=normalize(TransformWorldToViewDir(normalize(i.normalWS)));
                return float4(light.shadowAttenuation,depth,OctEncode(n));
            }
            ENDHLSL
        }
        Pass
        {
            Name "SparseShadowInputs"
            Tags {"LightMode"="SparseShadowInputs"}
            Cull [_Cull] ZWrite On ZTest LEqual
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment SparseInputs
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE
            #pragma multi_compile _ _CLUSTER_LIGHT_LOOP
            struct SparseOutput {float4 spatial:SV_Target0;float4 aux:SV_Target1;};
            // 向多个渲染目标写入稀疏阴影输入及其辅助几何信息。
            SparseOutput SparseInputs(Varyings i)
            {
                float3 p=NSStudyPCSS(i.positionWS);SparseOutput o;
                float3 n=normalize(TransformWorldToViewDir(normalize(i.normalWS)));
                o.spatial=float4(p.x,saturate(-TransformWorldToView(i.positionWS).z/100),OctEncode(n));
                o.aux=float4(_SparseRawBlocker>.5?p.y:saturate(p.y/4),p.z,_NSStudyRadiusDegrees*PI/180,_NSStudyReceiver);return o;
            }
            ENDHLSL
        }
        UsePass "Universal Render Pipeline/Lit/ShadowCaster"
        UsePass "Universal Render Pipeline/Lit/DepthOnly"
        UsePass "Universal Render Pipeline/Lit/DepthNormals"
    }
}
