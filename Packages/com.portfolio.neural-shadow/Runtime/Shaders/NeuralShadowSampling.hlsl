#ifndef NSV14_SAMPLING_INCLUDED
#define NSV14_SAMPLING_INCLUDED
// 将 FP32 可见度和接收表面深度打包，使每个域只需绑定一个纹理。
// 地形现有的分层材质已接近 D3D11 的纹理绑定数量上限。
TEXTURE2D(_NSV14Shadow);
TEXTURE2D(_NSV14WaterShadow);
float _NSV14Enabled, _NSV14WaterEnabled;
// 读取神经阴影并检查接收表面条件，返回主光应使用的阴影衰减。
half NSV14Resolve(half original, float3 positionWS, float2 uv)
{
    #if defined(_RECEIVE_SHADOWS_OFF)
    return original;
    #endif
    if(_NSV14Enabled<.5 || any(uv<0) || any(uv>1))return original;
    float2 receiver=SAMPLE_TEXTURE2D_LOD(_NSV14Shadow,sampler_PointClamp,uv,0).rg;
    float depth=-TransformWorldToView(positionWS).z;
    if(receiver.y<=0 || abs(receiver.y-depth)>max(.03,.005*depth))return original;
    return saturate(receiver.x);
}
// 按水面深度和接收条件读取对应神经阴影，供水面主光照明使用。
half NSV14ResolveWater(half original,float3 positionWS,float2 uv)
{
    if(_NSV14WaterEnabled<.5 || any(uv<0) || any(uv>1))return original;
    float depth=-TransformWorldToView(positionWS).z;
    float2 receiver=SAMPLE_TEXTURE2D_LOD(_NSV14WaterShadow,sampler_PointClamp,uv,0).rg;
    if(receiver.y<=0 || abs(receiver.y-depth)>max(.03,.005*depth))return original;
    return saturate(receiver.x);
}
#endif
