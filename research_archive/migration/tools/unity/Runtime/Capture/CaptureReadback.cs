using UnityEngine;
namespace NeuralShadow.Capture { public static class CaptureReadback {
internal static float[] Read(RenderTexture source,bool scalar)
        {
            int w=source.width,h=source.height,stride=w*(scalar?1:4);var texture=new Texture2D(w,h,scalar?TextureFormat.RFloat:TextureFormat.RGBAFloat,false,true);var previous=RenderTexture.active;
            try{RenderTexture.active=source;texture.ReadPixels(new Rect(0,0,w,h),0,0);texture.Apply();var p=texture.GetPixelData<float>(0);var values=new float[stride*h];for(int y=0;y<h;y++)for(int x=0;x<stride;x++)values[y*stride+x]=p[(h-1-y)*stride+x];return values;}
            finally{RenderTexture.active=previous;UnityEngine.Object.Destroy(texture);}
        }
}}
