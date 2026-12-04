using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using UnityEngine;
namespace NeuralShadow.Capture
{
    // 采集诊断使用实际渲染器和顶点着色器，确保可见性与深度顺序一致。
    // 上一帧蒙皮顶点仍由 CPU 独立烘焙，必须通过单独的投影检查。
    public sealed class SurfaceMotionCapture:IDisposable
    {
        sealed class Surface {public Renderer renderer;public Mesh baked;public Material[] originals;public MaterialPropertyBlock originalBlock;public Vector3[] previous;public Matrix4x4 previousMatrix;public GraphicsBuffer previousBuffer;public int id;public bool initialized;}
        readonly List<Surface> surfaces=new List<Surface>();readonly Dictionary<Material,Material> materials=new Dictionary<Material,Material>();
        [Serializable] public sealed class GeometrySource {public int id;public bool skinned;public Vector3[] current,previous,local;public float[] local_to_world,previous_object;public int[] triangles;}
        [Serializable] public sealed class ProjectionSource {public float[] current_view,previous_view,current_projection,gpu_projection,gpu_view_projection;public float tan,aspect,previous_tan,previous_aspect;public GeometrySource[] surfaces;}
        ProjectionSource projection;
        // 按行将四乘四矩阵展开为数组，供采集元数据保存。
        static float[] Matrix(Matrix4x4 m){var a=new float[16];for(int i=0;i<4;i++)for(int j=0;j<4;j++)a[i*4+j]=m[i,j];return a;}
        // 导出当前几何或渲染来源信息，供采集结果追溯。
        public void WriteSource(string path){using(var file=File.Create(path))using(var zip=new GZipStream(file,System.IO.Compression.CompressionLevel.Optimal))using(var writer=new StreamWriter(zip))writer.Write(JsonUtility.ToJson(projection));}
        Matrix4x4 previousView;float previousTan,previousAspect;bool initialized;
        // 初始化 SurfaceMotionCapture，保存构造参数及后续操作所需的状态。
        public SurfaceMotionCapture(ShadowCaptureScene scene,Shader shader)
        {
            Shader.SetGlobalInt("_CaptureDiagnosticMode",-1);int id=0;
            foreach(var renderer in scene.Surfaces)
            {
                var s=new Surface{renderer=renderer,id=(renderer.gameObject.layer==27?1:-1)*++id,originals=renderer.sharedMaterials,originalBlock=new MaterialPropertyBlock()};renderer.GetPropertyBlock(s.originalBlock);
                var replacement=new Material[s.originals.Length];for(int i=0;i<replacement.Length;i++){var original=s.originals[i];if(!materials.TryGetValue(original,out var m)){m=new Material(original);m.shader=shader;materials.Add(original,m);}replacement[i]=m;}renderer.sharedMaterials=replacement;
                var block=new MaterialPropertyBlock();renderer.GetPropertyBlock(block);block.SetFloat("_ObjectId",s.id);block.SetFloat("_CaptureSkinned",renderer is SkinnedMeshRenderer?1:0);block.SetMatrix("_CapturePreviousObject",renderer.localToWorldMatrix);
                if(renderer is SkinnedMeshRenderer skin){s.baked=new Mesh();s.previousBuffer=new GraphicsBuffer(GraphicsBuffer.Target.Structured,skin.sharedMesh.vertexCount,12);s.previousBuffer.SetData(new Vector3[skin.sharedMesh.vertexCount]);block.SetBuffer("_CapturePreviousVertices",s.previousBuffer);}
                renderer.SetPropertyBlock(block);surfaces.Add(s);
            }
        }
        // 保存当前表面与相机变换，并绑定上一帧数据，供运动对应关系采集使用。
        public void Prepare(Camera view)
        {
            if(!initialized){previousView=view.worldToCameraMatrix;previousTan=Mathf.Tan(view.fieldOfView*Mathf.Deg2Rad*.5f);previousAspect=view.aspect;}
            Shader.SetGlobalMatrix("_CapturePreviousView",previousView);Shader.SetGlobalVector("_CapturePreviousCamera",new Vector4(previousTan,previousAspect,0,0));
            var source=new List<GeometrySource>();
            var gpu=GL.GetGPUProjectionMatrix(view.projectionMatrix,true);
            projection=new ProjectionSource{current_projection=Matrix(view.projectionMatrix),gpu_projection=Matrix(gpu),gpu_view_projection=Matrix(gpu*view.worldToCameraMatrix),current_view=Matrix(view.worldToCameraMatrix),previous_view=Matrix(previousView),tan=Mathf.Tan(view.fieldOfView*Mathf.Deg2Rad*.5f),aspect=view.aspect,previous_tan=previousTan,previous_aspect=previousAspect};
            foreach(var s in surfaces)
            {
                var matrix=s.renderer.localToWorldMatrix;var block=new MaterialPropertyBlock();s.renderer.GetPropertyBlock(block);block.SetMatrix("_CapturePreviousObject",s.initialized?s.previousMatrix:matrix);
                Mesh mesh;
                if(s.baked!=null){((SkinnedMeshRenderer)s.renderer).BakeMesh(s.baked);mesh=s.baked;}else mesh=s.renderer.GetComponent<MeshFilter>().sharedMesh;
                var local=mesh.vertices;var vertices=new Vector3[local.Length];var previous=new Vector3[local.Length];
                for(int i=0;i<vertices.Length;i++){vertices[i]=matrix.MultiplyPoint3x4(local[i]);previous[i]=s.baked!=null?(s.previous??vertices)[i]:(s.initialized?s.previousMatrix:matrix).MultiplyPoint3x4(local[i]);}
                if(s.baked!=null){s.previousBuffer.SetData(previous);block.SetBuffer("_CapturePreviousVertices",s.previousBuffer);s.previous=vertices;}
                source.Add(new GeometrySource{id=s.id,skinned=s.baked!=null,local=local,local_to_world=Matrix(matrix),previous_object=Matrix(s.initialized?s.previousMatrix:matrix),current=vertices,previous=previous,triangles=mesh.triangles});
                s.renderer.SetPropertyBlock(block);s.previousMatrix=matrix;s.initialized=true;
            }
            projection.surfaces=source.ToArray();previousView=view.worldToCameraMatrix;previousTan=Mathf.Tan(view.fieldOfView*Mathf.Deg2Rad*.5f);previousAspect=view.aspect;initialized=true;
        }
        // 释放本对象持有的渲染、推理或临时资源。
        public void Dispose(){foreach(var s in surfaces){if(s.renderer!=null){s.renderer.sharedMaterials=s.originals;s.renderer.SetPropertyBlock(s.originalBlock);}s.previousBuffer?.Dispose();UnityEngine.Object.Destroy(s.baked);}foreach(var m in materials.Values)UnityEngine.Object.Destroy(m);Shader.SetGlobalInt("_CaptureDiagnosticMode",-1);}
    }
}
