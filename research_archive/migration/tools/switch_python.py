"""Replace the importable experiment tree with the independent current package."""
from pathlib import Path
import shutil
import json

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'research_archive/original_layout'
MOVES=[]


def archive(relative):
    src=ROOT/relative;dst=ARCHIVE/relative
    if not src.exists():return
    if not src.resolve().is_relative_to(ROOT) or not dst.resolve().is_relative_to(ARCHIVE):raise ValueError('Outside workspace')
    if dst.exists():raise FileExistsError(dst)
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(src),str(dst))
    MOVES.append(dict(source=relative,target=dst.relative_to(ROOT).as_posix()))


def main():
    for relative in ['neural_shadow/src','neural_shadow/scripts','neural_shadow/tests','neural_shadow/cli',
                     'neural_shadow/contracts','neural_shadow/native','neural_shadow/integration','neural_shadow/validation_v3',
                     'neural_shadow/research_baselines','neural_shadow/case_study','neural_shadow/docs']:
        archive(relative)
    target=ROOT/'neural_shadow/src/neural_shadow'
    shutil.copytree(ROOT/'tools/restructure_v14/staging/neural_shadow',target)
    for p in list((ROOT/'neural_shadow/configs').iterdir()):
        if p.name not in ['v14','backbone_v3']:archive(p.relative_to(ROOT).as_posix())
    for p in list((ROOT/'neural_shadow/datasets').iterdir()):
        if p.name not in ['v14','backbone_v3']:archive(p.relative_to(ROOT).as_posix())
    for p in list((ROOT/'neural_shadow').glob('*.cmd'))+list((ROOT/'neural_shadow').glob('README*.md')):
        archive(p.relative_to(ROOT).as_posix())
    release=ROOT/'neural_shadow/releases/neural_shadow_v14_unity_1.0.0'
    if release.exists():
        release.rename(release.with_name('v14_unity_frozen'))
        MOVES.append(dict(source='neural_shadow/releases/neural_shadow_v14_unity_1.0.0',target='neural_shadow/releases/v14_unity_frozen'))
    build=ROOT/'neural_shadow/builds/NeuralShadow_v3_final020'
    if build.exists():
        dst=ROOT/'neural_shadow/releases/v3_player';build.rename(dst)
        MOVES.append(dict(source=build.relative_to(ROOT).as_posix(),target=dst.relative_to(ROOT).as_posix()))
    archive('neural_shadow/builds')
    archive('neural_shadow/artifacts')
    for p in list((ROOT/'neural_shadow/releases').iterdir()):
        if p.name not in ['v14_unity_frozen','v3_player']:archive(p.relative_to(ROOT).as_posix())
    (ROOT/'neural_shadow/artifacts/v14').mkdir(parents=True)
    (ROOT/'neural_shadow/tests').mkdir()
    (ROOT/'neural_shadow/docs').mkdir()
    (ROOT/'research_archive/migration/python_moves.json').write_text(json.dumps(MOVES,indent=2),encoding='utf8')
    print(json.dumps(dict(archived_roots=len(MOVES),current_modules=len(list(target.rglob('*.py'))))))


if __name__=='__main__':main()
