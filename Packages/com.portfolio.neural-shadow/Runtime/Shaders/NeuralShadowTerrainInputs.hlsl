#include "Packages/com.unity.render-pipelines.universal/Shaders/Terrain/TerrainLitInput.hlsl"
#include "NeuralShadowInputs.hlsl"
struct NSTerrainAttributes{float4 positionOS:POSITION;float3 normalOS:NORMAL;float2 uv:TEXCOORD0;UNITY_VERTEX_INPUT_INSTANCE_ID};
struct NSTerrainVaryings{float4 positionCS:SV_POSITION;float3 positionWS:TEXCOORD0;float3 normalWS:TEXCOORD1;float2 uv:TEXCOORD2;UNITY_VERTEX_INPUT_INSTANCE_ID};
// 准备地形顶点的当前与历史几何信息，供阴影输入通道使用。
NSTerrainVaryings NSTerrainVertex(NSTerrainAttributes v)
{
    NSTerrainVaryings o;UNITY_SETUP_INSTANCE_ID(v);UNITY_TRANSFER_INSTANCE_ID(v,o);TerrainInstancing(v.positionOS,v.normalOS,v.uv);
    o.positionWS=TransformObjectToWorld(v.positionOS.xyz);o.normalWS=TransformObjectToWorldNormal(v.normalOS);o.positionCS=TransformWorldToHClip(o.positionWS);o.uv=v.uv;return o;
}
// 根据地形孔洞或裁剪条件排除无效片元。
void NSTerrainClip(float2 uv){
    #if defined(_ALPHATEST_ON)
    ClipHoles(uv);
    #endif
}
// 输出地形表面的稀疏阴影模型输入。
NSSparseOutput NSTerrainSparse(NSTerrainVaryings v){UNITY_SETUP_INSTANCE_ID(v);NSTerrainClip(v.uv);return NSPackSparse(v.positionWS,v.normalWS);}
// 输出地形表面的原生分辨率阴影与几何输入。
NSNativeOutput NSTerrainNative(NSTerrainVaryings v){UNITY_SETUP_INSTANCE_ID(v);NSTerrainClip(v.uv);return NSPackNative(v.positionCS,v.positionWS,v.normalWS,v.positionWS);}
