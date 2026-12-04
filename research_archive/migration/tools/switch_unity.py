"""Relocate old Unity assets outside compilation and install the current harness."""
from pathlib import Path
import shutil
import json

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'research_archive/original_layout'


def main():
    moves=[]
    for relative in ['NeuralRendering/Assets/NeuralShadow','NeuralRendering/Assets/Editor']:
        src=ROOT/relative;dst=ARCHIVE/relative
        if not src.resolve().is_relative_to(ROOT) or not dst.resolve().is_relative_to(ARCHIVE):raise ValueError('Outside workspace')
        if dst.exists():raise FileExistsError(dst)
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(src),str(dst));moves.append(dict(source=relative,target=dst.relative_to(ROOT).as_posix()))
        meta=src.with_suffix('.meta')
        if meta.exists():
            shutil.move(str(meta),str(dst.with_suffix('.meta')))
            moves.append(dict(source=meta.relative_to(ROOT).as_posix(),target=dst.with_suffix('.meta').relative_to(ROOT).as_posix()))
    target=ROOT/'NeuralRendering/Assets/NeuralShadow'
    shutil.copytree(ROOT/'tools/restructure_v14/unity',target)
    modeldir=target/'Models';modeldir.mkdir()
    shutil.copy2(ARCHIVE/'NeuralRendering/Assets/NeuralShadow/Models/Optimization/sparse_shadow_v3.contract.json',modeldir/'v3_backbone.contract.json')
    shutil.copy2(ROOT/'neural_shadow/datasets/v14/evaluation/composite_motion/manifest.json',modeldir/'demo_manifest.json')
    manifest=ROOT/'NeuralRendering/Packages/manifest.json'
    cfg=json.loads(manifest.read_text(encoding='utf-8-sig'))
    cfg['dependencies']['com.portfolio.neural-shadow']='file:../../Packages/com.portfolio.neural-shadow'
    for key in ['com.unity.ai.inference','com.unity.ai.assistant']:
        cfg['dependencies'].pop(key,None)
    manifest.write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf8')
    (ROOT/'research_archive/migration/unity_moves.json').write_text(json.dumps(moves,indent=2),encoding='utf8')
    print(json.dumps(dict(moved=len(moves),current_files=sum(1 for p in target.rglob('*') if p.is_file()))))


if __name__=='__main__':main()
