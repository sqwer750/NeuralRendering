#ifndef NS_STUDY_PCSS_INCLUDED
#define NS_STUDY_PCSS_INCLUDED
int _NSStudySamples;
float _NSStudyRadiusDegrees;
// 生成可重复的圆盘采样点，用于软阴影采样。
float2 NSStudyDisc(int i,int count)
{
    float a=i*2.39996323;
    return sqrt((i+0.5)/count)*float2(cos(a),sin(a));
}
// xyz 分别表示可见度、遮挡物与接收表面的间距（米）、遮挡物占比。
float3 NSStudyPCSSCount(float3 positionWS,int requestedSamples)
{
    #if !defined(MAIN_LIGHT_CALCULATE_SHADOWS)
    return float3(1,0,0);
    #else
    int cascade=0;
    #if defined(_MAIN_LIGHT_SHADOWS_CASCADE)
    cascade=(int)ComputeCascadeIndex(positionWS);
    if(cascade>=MAX_SHADOW_CASCADES)return float3(1,0,0);
    #endif
    float4 c=TransformWorldToShadowCoord(positionWS);
    if(BEYOND_SHADOW_FAR(c))return float3(1,0,0);
    float uvScale=length(_MainLightWorldToShadow[cascade][0].xyz);
    float depthScale=max(length(_MainLightWorldToShadow[cascade][2].xyz),1e-6);
    float angular=tan(radians(clamp(_NSStudyRadiusDegrees,0,5)));
    float2 lo=0,hi=1;
    #if defined(_MAIN_LIGHT_SHADOWS_CASCADE)
    lo=floor(c.xy*2)*0.5;hi=lo+0.5;
    #endif
    lo+=_MainLightShadowmapSize.xy*0.5;hi-=_MainLightShadowmapSize.xy*0.5;
    int count=clamp(requestedSamples,1,256);
    float sum=0,blockers=0;
    float search=max(angular*4*uvScale,_MainLightShadowmapSize.x);
    [loop] for(int i=0;i<count;i++)
    {
        float2 uv=clamp(c.xy+NSStudyDisc(i,count)*search,lo,hi);
        float z=SAMPLE_TEXTURE2D_LOD(_MainLightShadowmapTexture,sampler_PointClamp,uv,0).r;
        #if UNITY_REVERSED_Z
        bool blocked=z>c.z+1e-6;
        #else
        bool blocked=z<c.z-1e-6;
        #endif
        if(blocked){sum+=z;blockers++;}
    }
    if(blockers==0)return float3(1,0,0);
    float separation=abs(c.z-sum/blockers)/depthScale;
    float radius=max(angular*separation*uvScale,_MainLightShadowmapSize.x*0.5);
    float visibility=0;
    [loop] for(int j=0;j<count;j++)
    {
        float2 uv=clamp(c.xy+NSStudyDisc(j,count)*radius,lo,hi);
        visibility+=SAMPLE_TEXTURE2D_SHADOW(_MainLightShadowmapTexture,sampler_LinearClampCompare,float3(uv,c.z));
    }
    float shadow=lerp(1,visibility/count,_MainLightShadowParams.x);
    return float3(lerp(shadow,1,GetMainLightShadowFade(positionWS)),separation,blockers/count);
    #endif
}
// 使用当前实验的采样配置求取 PCSS 阴影及遮挡物统计量。
float3 NSStudyPCSS(float3 positionWS){return NSStudyPCSSCount(positionWS,_NSStudySamples);}
#endif
