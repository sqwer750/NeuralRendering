"""Own the capture algorithms required by V14 under descriptive current types."""
from pathlib import Path
import re
import json
import shutil

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'research_archive/pre_refactor_sources/NeuralRendering/Assets/NeuralShadow'
OUT=ROOT/'tools/restructure_v14/unity'
RENAMES={
 'NeuralShadow.Runtime.Optimization':'NeuralShadow.Capture',
 'V14StudyScene':'ShadowCaptureScene','V14Case':'ShadowCaptureCase','V14Manifest':'ShadowCaptureManifest',
 'V6StudyScene':'ShadowCaptureScene','V6Case':'ShadowCaptureCase','V12Case':'ShadowCaptureCase',
 'V4StudyScene':'CaptureLayoutBuilder','V4Case':'CaptureLayout','V4Manifest':'CaptureLayoutManifest',
 'V14SceneContent':'CompositeSceneContent','V11SceneContent':'ExpandedSceneContent','V12SceneContent':'HardSceneContent',
 'V14MotionCapture':'SurfaceMotionCapture','V14CaptureStudy':'ShadowDatasetCapture',
 'V11DiskSampling':'ReferenceDiskSampler','V4Methods':'CaptureArguments',
 'ShadowStudyController':'ShadowCaptureContext','SparseShadowCamera':'BackboneCaptureCamera',
 'SparseShadowRendererFeature':'BackboneCaptureRendererFeature','V3ModelBinding':'BackboneCaptureBinding',
 'V3StudyEvaluation':'CaptureReadback','_V6':'_Capture','_V4':'_Capture',
 '-v6':'-capture','V6_CAPTURE':'SHADOW_CAPTURE'}


def transformed(text):
    for a,b in sorted(RENAMES.items(),key=lambda pair:-len(pair[0])):text=text.replace(a,b)
    return text
def write(rel,text):
    p=OUT/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf8')
def load(rel):return (OLD/rel).read_text(encoding='utf-8-sig')
def method(text,marker):
    masked=re.sub(r'@"(?:[^"]|"")*"|"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/',lambda m:' '*len(m[0]),text)
    start=text.index(marker);brace=masked.index('{',start);level=1;end=brace+1
    while level:
        level+=(masked[end]=='{')-(masked[end]=='}');end+=1
    return text[start:end]


def main():
    scene=load('Runtime/Optimization/V14StudyScene.cs')
    scene=scene.replace('c.content_version==14?new GameObject("V14_"+c.id)', 'c.content_version>=11?new GameObject("Capture_"+c.id)')
    scene=scene.replace('if(c.content_version==14)V14SceneContent.Populate(root,c,view,sun,receiver,caster);',
        'if(c.content_version==14)V14SceneContent.Populate(root,c,view,sun,receiver,caster);\n'
        '            else if(c.content_version==12)V12SceneContent.Populate(root,c,view,sun,receiver,caster);\n'
        '            else if(c.content_version==11)V11SceneContent.Populate(root,c,view,sun,receiver,caster);')
    scene=scene.replace('if(c.content_version==14){ApplyExpanded(frame);return;}',
        'if(c.content_version==14){ApplyCompositeMotion(frame);return;}\n'
        '            if(c.content_version==12){ApplyHardMotion(frame);return;}\n'
        '            if(c.content_version==11){ApplyExpandedMotion(frame);return;}')
    scene=scene.replace('void ApplyExpanded(int frame)','void ApplyCompositeMotion(int frame)')
    insertion='\n'+method(load('Runtime/Optimization/V6StudyScene.cs'),'void ApplyExpanded(int frame)').replace('ApplyExpanded(','ApplyExpandedMotion(')
    insertion+='\n'+method(load('Runtime/Optimization/V12StudyScene.cs'),'void ApplyExpanded(int frame)').replace('ApplyExpanded(','ApplyHardMotion(')
    point=scene.rfind('\n    }');scene=scene[:point]+insertion+scene[point:]
    write('Runtime/Capture/ShadowCaptureScene.cs',transformed(scene))
    layout=load('Runtime/Optimization/V4StudyScene.cs').replace('public V3Case legacy;','')
    layout=re.sub(r'\s*if\(c\.legacy!=null.*?return prior;\}', '',layout)
    write('Runtime/Capture/CaptureLayoutBuilder.cs',transformed(layout))
    for source,target in [('V11SceneContent.cs','ExpandedSceneContent.cs'),('V12SceneContent.cs','HardSceneContent.cs'),
                           ('V14SceneContent.cs','CompositeSceneContent.cs'),('V11DiskSampling.cs','ReferenceDiskSampler.cs'),
                           ('V14MotionCapture.cs','SurfaceMotionCapture.cs'),('SparseShadowCamera.cs','BackboneCaptureCamera.cs')]:
        write('Runtime/Capture/'+target,transformed(load('Runtime/Optimization/'+source)))
    capture=load('Runtime/Optimization/V14CaptureStudy.cs')
    capture=capture.replace('c.content_version==14','c.content_version>=11')
    write('Runtime/Capture/ShadowDatasetCapture.cs',transformed(capture))
    renderer=load('Runtime/Optimization/SparseShadowRendererFeature.cs')
    renderer=renderer.replace('using NeuralShadow.Runtime.Inference;','using NeuralShadow.V14;').replace('using NeuralShadow.Runtime.Rendering;','')
    renderer=renderer.replace('public SparseShadowInference runner;','').replace('public SparseShadowComputeInference compute;','public FrozenSpatialInference compute;')
    renderer=renderer.replace('compute?.AllocatedTextureBytes','compute?.Bytes')
    renderer=renderer.replace('if(!bypass){if(useCompute)compute=new SparseShadowComputeInference(specialized,contract,useHalfPrecision);else runner=new SparseShadowInference(m,contract);}',
                              'if(!bypass)compute=new FrozenSpatialInference(specialized,useHalfPrecision);')
    renderer=renderer.replace('runner?.Dispose();','').replace('runner=null;','')
    renderer=re.sub(r'NeuralShadowNativeGpuTimer.Mark\(c.cmd,\d+\);','',renderer)
    renderer=renderer.replace('if(data.state.fused)data.state.compute.Schedule(cmd,data.state.spatial.rt,data.state.aux.rt,data.state.result.rt,data.light);else data.state.runner.Schedule(cmd,data.state.spatial.rt,data.state.aux.rt,data.state.result.rt,data.light);',
                              'data.state.compute.Schedule(cmd,data.state.spatial.rt,data.state.aux.rt,data.state.result.rt,data.light);')
    write('Runtime/Capture/BackboneCaptureRendererFeature.cs',transformed(renderer))
    read=method(load('Runtime/Optimization/V3StudyEvaluation.cs'),'internal static float[] Read(RenderTexture source,bool scalar)')
    write('Runtime/Capture/CaptureReadback.cs','using UnityEngine;\nnamespace NeuralShadow.Capture { public static class CaptureReadback {\n'+read+'\n}}\n')
    for source,target in [('V6StudyLit.shader','ShadowCapture.shader'),('StudyPCSS.hlsl','CapturePCSS.hlsl'),
                           ('V11TeacherAccumulate.compute','ReferenceShadowAccumulate.compute')]:
        shader=transformed(load('Shaders/Optimization/'+source)).replace('StudyPCSS.hlsl','CapturePCSS.hlsl')
        shader=shader.replace('Neural Shadow/V6 Study Lit','Neural Shadow/Capture')
        write('Shaders/Capture/'+target,shader)
    # Explicit assemblies prevent unrelated historical tooling from joining the current compile.
    write('Runtime/Capture/NeuralShadow.Capture.asmdef',json.dumps(dict(name='NeuralShadow.Capture',rootNamespace='NeuralShadow.Capture',
        references=['NeuralShadow.V14.Runtime','Unity.RenderPipelines.Core.Runtime','Unity.RenderPipelines.Universal.Runtime']),indent=2))
    write('Editor/NeuralShadow.Editor.asmdef',json.dumps(dict(name='NeuralShadow.Current.Editor',references=[
        'NeuralShadow.Capture','NeuralShadow.V14.Runtime','Unity.RenderPipelines.Core.Runtime','Unity.RenderPipelines.Universal.Runtime'],includePlatforms=['Editor']),indent=2))
    tests=load('Tests/EditMode/Deployment/V14CompactGpuTests.cs')
    tests=tests.replace('using NeuralShadow.Runtime.Inference;','using NeuralShadow.V14;')
    tests=tests.replace('../neural_shadow/artifacts/runtime/v14_gpu_fixtures001','../neural_shadow/datasets/v14/gpu_fixtures')
    tests=tests.replace('Assets/NeuralShadow/Shaders/Optimization/V14Compact.compute','Packages/com.portfolio.neural-shadow/Runtime/Shaders/V14Compact.compute')
    write('Tests/EditMode/V14CompactGpuTests.cs',tests)
    write('Tests/EditMode/NeuralShadow.Current.Tests.asmdef',json.dumps(dict(name='NeuralShadow.Current.Tests',references=[
        'NeuralShadow.Capture','NeuralShadow.V14.Runtime'],includePlatforms=['Editor'],optionalUnityReferences=['TestAssemblies']),indent=2))
    # Resource identifiers inside frozen dataset manifests are stable data IDs, not module imports.
    if (OLD/'Resources').exists():shutil.copytree(OLD/'Resources',OUT/'Resources',dirs_exist_ok=True)
    print(json.dumps(dict(current_unity_files=len(list(OUT.rglob('*'))))))


if __name__=='__main__':main()
