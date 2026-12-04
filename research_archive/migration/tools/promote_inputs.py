"""Move inputs by current ownership, keeping historical records byte-for-byte."""
from pathlib import Path
import json
import shutil
import hashlib

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'research_archive'
MOVES=[]


def read(path):return json.loads((ROOT/path).read_text(encoding='utf-8-sig'))
def write(path,value):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def move(source,target):
    src,dst=ROOT/source,ROOT/target
    if not src.exists():raise FileNotFoundError(src)
    if dst.exists():raise FileExistsError(dst)
    if not src.resolve().is_relative_to(ROOT) or not dst.resolve().is_relative_to(ROOT):raise ValueError('Outside workspace')
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.move(str(src),str(dst));MOVES.append(dict(source=source,target=target))
def copy(source,target):
    src,dst=ROOT/source,ROOT/target;dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():raise FileExistsError(dst)
    shutil.copy2(src,dst);MOVES.append(dict(source=source,target=target,copy=True,sha256=sha(dst)))


def main():
    if (ARCHIVE/'migration/promoted_inputs.json').exists():raise FileExistsError('Inputs already promoted')
    oldcfg=read('neural_shadow/configs/optimization_v14_experiment.json')
    oldmanifest=read('neural_shadow/research_baselines/v14_small_s934702/manifest.json')
    copy('neural_shadow/research_baselines/v14_small_s934702/selected.pt','neural_shadow/models/v14_small/selected.pt')
    copy('neural_shadow/research_baselines/v14_small_s934702/metrics.json','neural_shadow/models/v14_small/metrics.json')
    copy('neural_shadow/artifacts/optimization/v9_training001/temporal_joint/epoch020.pt','neural_shadow/models/v14_small/reference_bootstrap.pt')
    move('neural_shadow/releases/neural_shadow_sparse_v003','neural_shadow/models/v3_backbone')
    domains={}
    for cache,key,name in [('v12_cache001','anchor','spatial_anchor'),('v12_cache001','old','base_motion'),
                           ('v12_cache001','new','expanded_motion'),('v12_cache001','hard','hard_motion'),
                           ('v14_cache001','hard','composite_motion')]:
        receipt=read(f'neural_shadow/artifacts/optimization/{cache}/{key}_receipt.json');rows=[]
        for row in receipt['shards']:
            source=row['path'].replace('\\','/')
            target=f'neural_shadow/datasets/v14/queries/{name}/'+Path(source).name
            if sha(ROOT/source)!=row['sha256']:raise ValueError('Shard changed: '+source)
            move(source,target);rows.append(dict(path=target,queries=row['queries'],sha256=row['sha256']))
        domains[name]=dict(queries=receipt['queries'],shards=rows,test_pixel_groups=[],
            origin_receipt=f'neural_shadow/artifacts/optimization/{cache}/{key}_receipt.json')
    write('neural_shadow/datasets/v14/queries/manifest.json',dict(schema=1,domains=domains,test_pixel_groups=[]))
    for old,new in [('v14_training_capture001','captures/composite_motion'),
                    ('v11_validation_capture002','evaluation/expanded_motion'),
                    ('v14_validation_capture001','evaluation/composite_motion'),
                    ('v9_static_capture001','evaluation/static_native'),
                    ('v5_static_regression001','evaluation/static_regression')]:
        move('neural_shadow/artifacts/optimization/'+old,'neural_shadow/datasets/v14/'+new)
    for old,new in [('formal_v3_001','formal'),('v3_teacher_weighted004','teacher_reference')]:
        move('neural_shadow/datasets/'+old,'neural_shadow/datasets/backbone_v3/'+new)
    for source,target in [('optimization_v3_protocol.json','protocol.json'),('optimization_v3_training.json','training.json'),
                           ('optimization_v3_formal.json','capture_manifest.json')]:
        copy('neural_shadow/configs/'+source,'neural_shadow/configs/backbone_v3/'+target)
    base='neural_shadow/configs/v14/'
    bootstrap=read('neural_shadow/configs/optimization_v9_protocol.json')
    write(base+'bootstrap_training.json',dict(schema=1,seed=bootstrap['seed'],epochs=20,batch_size=8192,
        learning_rate=.002,minimum_learning_rate=.0002,gradient_clip=1.,loss_weights=bootstrap['loss_weights']['temporal_joint'],
        spatial_seed=928701,spatial_frames=1024,temporal_frames=512,spatial_queries_per_pair=2048,
        temporal_queries_per_pair=1024,training_queries=1441792,normal_cosine_min=.95,
        static_flow_threshold_pixels=.02,static_raw_change_threshold=.002))
    cfg={k:oldcfg[k] for k in ['learning_rate','minimum_learning_rate','gradient_clip','loss_weights','static_quality_ratio','checkpoints_every','extra_queries','extra_loss_weight']}
    cfg.update(schema=1,id='composite_quality_small_s934702',seed=934702,updates=5600,maximum_residual=.1,
        initial_checkpoint='neural_shadow/artifacts/v14/bootstrap/final.pt',
        query_manifest='neural_shadow/datasets/v14/queries/manifest.json',
        base_counts=dict(zip(['spatial_anchor','base_motion','expanded_motion','hard_motion'],oldcfg['base_counts'].values())))
    write(base+'training.json',cfg)
    features={k:oldcfg[k] for k in ['normal_cosine_min','static_flow_threshold_pixels','static_raw_change_threshold','region_quotas']}
    write(base+'features.json',features)
    captures={}
    for name,folder in [('spatial_pairs','v6_formal_training001'),('bootstrap_motion','v9_training_capture001'),
                         ('expanded_motion','v11_training_capture001'),('hard_motion','v12_training_capture001'),
                         ('base_validation','v6_formal_validation_view001')]:
        source=f'neural_shadow/artifacts/optimization/{folder}/manifest.json'
        if (ROOT/source).is_file():
            copy(source,base+'captures/'+name+'.json')
            captures[name]=dict(manifest=base+'captures/'+name+'.json',status='recapture_required',
                output='neural_shadow/datasets/v14/captures/'+name)
    # Composite and validation manifests are current data and retain their original bytes.
    captures['composite_motion']=dict(manifest='neural_shadow/datasets/v14/captures/composite_motion/manifest.json',
        status='available',output='neural_shadow/datasets/v14/captures/composite_motion')
    write(base+'capture_plan.json',dict(schema=1,captures=captures))
    for source,target in [('v7_calibration001/receipt.json','base_motion.json'),('v11_baseline001/calibration.json','expanded_motion.json')]:
        copy('neural_shadow/artifacts/optimization/'+source,'neural_shadow/datasets/v14/evaluation/calibration/'+target)
    evaluation=dict(features,additional_quality=oldcfg['additional_quality'],domains={
        'base_motion':dict(capture='neural_shadow/datasets/v14/captures/base_validation',frames=1920,sequences=16,
            calibration='neural_shadow/datasets/v14/evaluation/calibration/base_motion.json',holds=[],stops=[]),
        'expanded_motion':dict(capture='neural_shadow/datasets/v14/evaluation/expanded_motion',frames=384,sequences=6,
            calibration='neural_shadow/datasets/v14/evaluation/calibration/expanded_motion.json',holds=[[1,7],[24,31],[48,63]],stops=[24,48]),
        'composite_motion':dict(capture='neural_shadow/datasets/v14/evaluation/composite_motion',frames=192,sequences=6,
            holds=oldcfg['novel_holds'],stops=oldcfg['novel_stops'])})
    write(base+'evaluation.json',evaluation)
    specs=[]
    for name,capture,seed,mode,sampling,shared in [
        ('spatial_anchor','spatial_pairs',930701,'global','spatial_pair','base_curriculum'),
        ('base_motion','bootstrap_motion',930701,'global','consecutive','base_curriculum'),
        ('expanded_motion','expanded_motion',931701,'global','consecutive',None),
        ('hard_motion','hard_motion',932701,'per_sequence','consecutive',None),
        ('composite_motion','composite_motion',934701,'per_sequence','consecutive',None)]:
        specs.append(dict(name=name,capture='neural_shadow/datasets/v14/captures/'+capture,
            seed=seed,seed_mode=mode,sampling=sampling,shared_stream=shared))
    # Resolve the recorded expanded-pool seed rather than inferring it from the stage number.
    poolcfg=ROOT/'neural_shadow/artifacts/optimization/v11_pool_training002/registration.json'
    # The run protocol owns the seed used by the expanded pool.
    specs[2]['seed']=read('neural_shadow/configs/optimization_v11_protocol.json')['seed']
    write(base+'query_recipe.json',dict(features,domains=specs))
    manifest=dict(schema=2,id=oldmanifest['id'],checkpoint=dict(path='neural_shadow/models/v14_small/selected.pt',sha256=oldmanifest['checkpoint']['sha256']),
        architecture=dict(implementation='neural_shadow.v14.fusion_model.V14FusionHead',parameters=602,maximum_residual=.1),
        feature_backbone=dict(path='neural_shadow/models/v3_backbone/selected.pt',sha256=oldmanifest['feature_backbone']['sha256'],role='Frozen V3 feature producer'),
        training_recipe=base+'training.json',metrics='neural_shadow/models/v14_small/metrics.json',
        reference_bootstrap=dict(path='neural_shadow/models/v14_small/reference_bootstrap.pt',sha256=oldcfg['initial_checkpoint_sha256'],role='Historical numerical reference only; full reproduction trains a new initialization'),
        accepted_existing_errors=True,historical_failed_gates_retained=True,
        origin_manifest_sha256=sha(ROOT/'neural_shadow/research_baselines/v14_small_s934702/manifest.json'))
    write('neural_shadow/models/v14_small/manifest.json',manifest)
    write('research_archive/migration/promoted_inputs.json',MOVES)
    print(json.dumps(dict(promoted=len(MOVES),query_shards=sum(len(d['shards']) for d in domains.values()))))


if __name__=='__main__':main()
