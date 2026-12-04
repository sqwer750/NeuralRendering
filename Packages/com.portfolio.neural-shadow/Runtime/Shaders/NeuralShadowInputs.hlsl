#ifndef NSV14_INPUTS_INCLUDED
#define NSV14_INPUTS_INCLUDED
#include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"
float _NSV14ObjectId,_NSV14RadiusDegrees;
int _NSV14CascadeCount;
float4 _NSV14InputSize,_NSV14SparseSize;
float4x4 _NSV14PreviousView,_NSV14PreviousProjection;
TEXTURE2D(_NSV14Spatial);TEXTURE2D(_NSV14Aux);TEXTURE2D(_NSV14SpatialResult);
// 将三维法线编码为两个八面体分量，用于模型输入。
float2 NSOct(float3 n)
{
    n/=max(abs(n.x)+abs(n.y)+abs(n.z),1e-6);float2 p=n.xy;
    if(n.z<0)p=(1-abs(p.yx))*float2(p.x>=0?1:-1,p.y>=0?1:-1);return p;
}
// 按指定采样数计算 PCSS 阴影，并返回遮挡物相关统计。
float3 NSPCSS(float3 ws,int count)
{
    #if !defined(MAIN_LIGHT_CALCULATE_SHADOWS)
    return float3(1,0,0);
    #else
    int cascade=0;
    #if defined(_MAIN_LIGHT_SHADOWS_CASCADE)
    cascade=(int)ComputeCascadeIndex(ws);if(cascade>=_NSV14CascadeCount)return float3(1,0,0);
    #endif
    float4 c=TransformWorldToShadowCoord(ws);if(BEYOND_SHADOW_FAR(c))return float3(1,0,0);
    float2 uvScale=float2(length(_MainLightWorldToShadow[cascade][0].xyz),length(_MainLightWorldToShadow[cascade][1].xyz));
    float depthScale=max(length(_MainLightWorldToShadow[cascade][2].xyz),1e-6);
    float angular=tan(radians(clamp(_NSV14RadiusDegrees,0,5)));
    // URP 的双级联图集采用半高布局，不是四象限图集。
    float2 tile=_NSV14CascadeCount==1?float2(1,1):(_NSV14CascadeCount==2?float2(.5,1):float2(.5,.5));
    float2 lo=float2(cascade%2,cascade/2)*tile,hi=lo+tile;
    if(_NSV14CascadeCount==1){lo=0;hi=1;}
    lo+=_MainLightShadowmapSize.xy*.5;hi-=_MainLightShadowmapSize.xy*.5;
    float sum=0,blockers=0;
    float2 search=max(angular*4*uvScale,_MainLightShadowmapSize.xy);
    [loop]for(int i=0;i<count;i++)
    {
        float angle=i*2.39996323;float2 disc=sqrt((i+.5)/count)*float2(cos(angle),sin(angle));
        float2 uv=clamp(c.xy+disc*search,lo,hi);float z=SAMPLE_TEXTURE2D_LOD(_MainLightShadowmapTexture,sampler_PointClamp,uv,0).r;
        #if UNITY_REVERSED_Z
        bool blocked=z>c.z+1e-6;
        #else
        bool blocked=z<c.z-1e-6;
        #endif
        if(blocked){sum+=z;blockers++;}
    }
    if(blockers==0)return float3(1,0,0);
    float separation=abs(c.z-sum/blockers)/depthScale;
    float2 radius=max(angular*separation*uvScale,_MainLightShadowmapSize.xy*.5);
    float visibility=0;
    [loop]for(int j=0;j<count;j++)
    {
        float angle=j*2.39996323;float2 disc=sqrt((j+.5)/count)*float2(cos(angle),sin(angle));
        float2 uv=clamp(c.xy+disc*radius,lo,hi);
        visibility+=SAMPLE_TEXTURE2D_SHADOW(_MainLightShadowmapTexture,sampler_LinearClampCompare,float3(uv,c.z));
    }
    float value=lerp(1,visibility/count,_MainLightShadowParams.x);
    return float3(lerp(value,1,GetMainLightShadowFade(ws)),separation,blockers/count);
    #endif
}
struct NSSparseOutput{float4 spatial:SV_Target0;float4 aux:SV_Target1;};
// 打包稀疏阴影与几何辅助特征，写入对应渲染目标。
NSSparseOutput NSPackSparse(float3 ws,float3 normal)
{
    NSSparseOutput o;float3 p=NSPCSS(ws,8);float depth=-TransformWorldToView(ws).z;
    o.spatial=float4(p.x,saturate(depth/100),NSOct(normalize(TransformWorldToViewDir(normalize(normal)))));
    o.aux=float4(p.y,p.z,radians(_NSV14RadiusDegrees),1);return o;
}
// 利用当前表面几何重建稀疏空间预测，得到可见度与支持信息。
float2 NSResolveSpatial(float2 uv,float3 ws,float3 normal)
{
    float2 pixel=uv*_NSV14SparseSize.xy-.5,base=floor(pixel),fraction=frac(pixel);
    float depth=-TransformWorldToView(ws).z;float3 nv=normalize(TransformWorldToViewDir(normalize(normal)));
    float sum=0,mass=0;
    [unroll]for(int y=0;y<2;y++)[unroll]for(int x=0;x<2;x++)
    {
        float2 q=clamp(base+float2(x,y),0,_NSV14SparseSize.xy-1),suv=(q+.5)*_NSV14SparseSize.zw;
        float4 s=SAMPLE_TEXTURE2D_LOD(_NSV14Spatial,sampler_PointClamp,suv,0),a=SAMPLE_TEXTURE2D_LOD(_NSV14Aux,sampler_PointClamp,suv,0);
        float3 n=float3(s.zw,1-abs(s.z)-abs(s.w));if(n.z<0)n.xy=(1-abs(n.yx))*float2(n.x>=0?1:-1,n.y>=0?1:-1);
        float2 axis=lerp(1-fraction,fraction,float2(x,y));
        float weight=(a.w>.5 && abs(s.y*100-depth)<max(.03,.005*depth) && dot(normalize(n),nv)>.9)?axis.x*axis.y:0;
        sum+=weight*SAMPLE_TEXTURE2D_LOD(_NSV14SpatialResult,sampler_PointClamp,suv,0).r;mass+=weight;
    }
    return float2(mass<.001?NSPCSS(ws,8).x:saturate(sum/mass),mass);
}
struct NSNativeOutput{float4 inputs:SV_Target0;float4 geometry:SV_Target1;float4 motion:SV_Target2;float classic:SV_Target3;};
// 打包原生分辨率的阴影、几何和运动数据，供紧凑时序推理使用。
NSNativeOutput NSPackNative(float4 positionCS,float3 ws,float3 normal,float3 previousWS)
{
    NSNativeOutput o;float2 uv=positionCS.xy*_NSV14InputSize.zw;float2 spatial=NSResolveSpatial(uv,ws,normal);
    o.inputs=float4(NSPCSS(ws,8).x,spatial.x,spatial.y,1);
    o.geometry=float4(normalize(normal),-TransformWorldToView(ws).z);
    float4 prev=mul(_NSV14PreviousView,float4(previousWS,1)),clip=mul(_NSV14PreviousProjection,prev);
    float2 history=.5+.5*clip.xy/max(abs(clip.w),1e-6);history.y=1-history.y;
    o.motion=float4(history,-prev.z,_NSV14ObjectId);o.classic=NSPCSS(ws,32).x;return o;
}
#endif
