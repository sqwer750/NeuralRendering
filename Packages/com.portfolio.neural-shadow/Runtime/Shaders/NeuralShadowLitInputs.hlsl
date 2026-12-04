#include "Packages/com.unity.render-pipelines.universal/Shaders/LitInput.hlsl"
#include "NeuralShadowInputs.hlsl"
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/LODCrossFade.hlsl"
struct NSAttributes{float4 positionOS:POSITION;float3 normalOS:NORMAL;float2 uv:TEXCOORD0;UNITY_VERTEX_INPUT_INSTANCE_ID};
struct NSVaryings{float4 positionCS:SV_POSITION;float3 positionWS:TEXCOORD0;float3 normalWS:TEXCOORD1;float3 previousWS:TEXCOORD2;float2 uv:TEXCOORD3;UNITY_VERTEX_INPUT_INSTANCE_ID};
// 生成神经阴影采集所需的当前与历史顶点信息。
NSVaryings NSVertex(NSAttributes v)
{
    NSVaryings o;UNITY_SETUP_INSTANCE_ID(v);UNITY_TRANSFER_INSTANCE_ID(v,o);
    o.positionWS=TransformObjectToWorld(v.positionOS.xyz);o.positionCS=TransformWorldToHClip(o.positionWS);
    o.normalWS=TransformObjectToWorldNormal(v.normalOS);o.previousWS=mul(UNITY_PREV_MATRIX_M,v.positionOS).xyz;
    o.uv=TRANSFORM_TEX(v.uv,_BaseMap);return o;
}
// 按材质透明裁剪条件剔除不参与阴影输入的片元。
void NSClip(NSVaryings v)
{
    #if defined(_ALPHATEST_ON)
    Alpha(SampleAlbedoAlpha(v.uv,TEXTURE2D_ARGS(_BaseMap,sampler_BaseMap)).a,_BaseColor,_Cutoff);
    #endif
    #if defined(LOD_FADE_CROSSFADE)
    LODFadeCrossFade(v.positionCS);
    #endif
}
// 对普通材质片元执行裁剪并输出稀疏模型输入。
NSSparseOutput NSSparseFragment(NSVaryings v){UNITY_SETUP_INSTANCE_ID(v);NSClip(v);return NSPackSparse(v.positionWS,v.normalWS);}
// 对普通材质片元执行裁剪并输出原生分辨率输入。
NSNativeOutput NSNativeFragment(NSVaryings v){UNITY_SETUP_INSTANCE_ID(v);NSClip(v);return NSPackNative(v.positionCS,v.positionWS,v.normalWS,v.previousWS);}
