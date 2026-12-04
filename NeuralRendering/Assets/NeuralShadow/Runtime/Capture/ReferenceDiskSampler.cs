using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
namespace NeuralShadow.Capture
{
    // 对同一个均匀投影光源圆盘进行重要性采样。一半样本保持均匀分布；
    // 可见的掠射法线提供精确的圆弓形采样提议。
    public static class ReferenceDiskSampler
    {
        public struct Sample {public Vector2 point;public float importance;}
        sealed class Cap {public Vector2 axis;public double cut,area;public int pixels,count;}
        // 计算单位圆被指定弦截出的圆弓面积，供采样密度归一化。
        static double Area(double c)=>Math.Acos(c)-c*Math.Sqrt(Math.Max(0,1-c*c));
        // 取数值的小数部分，用于周期或采样位置计算。
        static double Frac(double x)=>x-Math.Floor(x);
        // 根据引导信息生成带重要性权重的圆盘样本。
        public static Sample[] Generate(float[] guide,Vector3 direction,Vector3 tangent,Vector3 bitangent,float radius,int count)
        {
            var bins=new Dictionary<(int,int,int),Cap>();double sine=radius/Math.Sqrt(1+radius*radius);
            for(int i=0;i<guide.Length;i+=4){
                if(guide[i+1]<=0)continue;
                float x=guide[i+2],y=guide[i+3],z=1-Mathf.Abs(x)-Mathf.Abs(y);
                if(z<0){float old=x;x=(1-Mathf.Abs(y))*(x>=0?1:-1);y=(1-Mathf.Abs(old))*(y>=0?1:-1);}
                var n=new Vector3(x,y,z).normalized;double dot=Vector3.Dot(n,direction);
                if(dot>=0||dot<=-sine)continue;
                var key=(Mathf.RoundToInt(n.x*512),Mathf.RoundToInt(n.y*512),Mathf.RoundToInt(n.z*512));
                if(bins.TryGetValue(key,out var cap)){cap.pixels++;continue;}
                var axis=new Vector2(Vector3.Dot(n,tangent),Vector3.Dot(n,bitangent));double cut=-dot/(radius*axis.magnitude);
                if(cut>=1||cut<=0)continue;
                bins[key]=new Cap{axis=axis.normalized,cut=cut,area=Area(cut),pixels=1};
            }
            var caps=bins.Values.Where(c=>c.pixels>=32&&c.area>1e-12).OrderByDescending(c=>c.pixels).Take(24).ToArray();
            int uniform=caps.Length==0?count:count/2;
            for(int i=0;i<caps.Length;i++)caps[i].count=(count-uniform)/caps.Length+(i<(count-uniform)%caps.Length?1:0);
            var result=new Sample[count];int index=0;
            // 计算圆盘样本的混合采样密度，并保存倒数密度权重。
            void Add(Vector2 q){
                double density=uniform/(double)count;
                foreach(var cap in caps)if(Vector2.Dot(q,cap.axis)>cap.cut)density+=cap.count/(double)count*Math.PI/cap.area;
                result[index++]=new Sample{point=q*radius,importance=(float)(1/density)};
            }
            for(int i=0;i<uniform;i++){double angle=(i+7)*2.399963229728653,rad=Math.Sqrt((i+.5)/uniform);Add(new Vector2((float)(rad*Math.Cos(angle)),(float)(rad*Math.Sin(angle))));}
            for(int k=0;k<caps.Length;k++){
                var cap=caps[k];var perpendicular=new Vector2(-cap.axis.y,cap.axis.x);
                for(int i=0;i<cap.count;i++){
                    double target=cap.area*(1-(i+.5)/cap.count),lo=cap.cut,hi=1;
                    for(int j=0;j<45;j++){double mid=(lo+hi)*.5;if(Area(mid)>target)lo=mid;else hi=mid;}
                    double u=(lo+hi)*.5,v=(2*Frac((i+1)*.618033988749895+k*.414213562373095)-1)*Math.Sqrt(Math.Max(0,1-u*u));
                    Add(cap.axis*(float)u+perpendicular*(float)v);
                }
            }
            return result;
        }
    }
}
