"""Finish the physical archive without deleting files or moving environments."""
from pathlib import Path
import shutil
import json

ROOT=Path(__file__).resolve().parents[2]
ARCHIVE=ROOT/'research_archive/original_layout'
MOVES=[]


def relocate(relative,target=None):
    src=ROOT/relative;dst=ROOT/target if target else ARCHIVE/relative
    if not src.exists():return
    if not src.resolve().is_relative_to(ROOT) or not dst.resolve().is_relative_to(ROOT):raise ValueError('Outside workspace')
    if dst.exists():raise FileExistsError(dst)
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(src),str(dst))
    MOVES.append(dict(source=relative,target=dst.relative_to(ROOT).as_posix()))


def main():
    relocate('output/v14_cloudweather/player005','neural_shadow/releases/v14_cloudweather_player')
    for path in list((ROOT/'output').iterdir()):
        if path.name!='v14':relocate(path.relative_to(ROOT).as_posix())
    for name in ['tiny-cuda-nn-src','before-nerfstudio.txt','ns-constraints.txt','MIGRATION_20261003.txt','tcnn-build.log','tcnn-local-build.log']:
        relocate(name)
    for path in list(ROOT.glob('*.cmd')):relocate(path.name)
    relocate('neural_shadow/requirements-windows-cu132.lock')
    # Old tutorial/default scenes are unrelated to the current generated V14 scenes.
    for name in ['TutorialInfo','Scenes']:
        relative='NeuralRendering/Assets/'+name
        relocate(relative);relocate(relative+'.meta')
    (ROOT/'research_archive/migration/remaining_moves.json').write_text(json.dumps(MOVES,indent=2),encoding='utf8')
    print(json.dumps(dict(relocated=len(MOVES))))


if __name__=='__main__':main()
