"""Run the owned Unity capture player with explicit manifests and independent outputs."""
from pathlib import Path
import json
import subprocess
import shutil
from neural_shadow.common.io import read_json,write_json,sha256
from neural_shadow.common.project import find_project_root


def capture_profile(profile,output,*,player=None,limit_cases=None,root=None):
    root=Path(root) if root else find_project_root();output=Path(output)
    spec=read_json(root/'neural_shadow/configs/v14/capture_plan.json')['captures'][profile]
    player=Path(player) if player else root/'output/v14/capture_player/NeuralShadowCapture.exe'
    if not player.is_file():raise FileNotFoundError('Build the current capture player first: '+str(player))
    render_settings=player.parent/'capture_render_settings.json'
    expected_settings=root/'neural_shadow/configs/v14/unity_capture_settings.json'
    if not render_settings.is_file() or sha256(render_settings)!=sha256(expected_settings):
        raise ValueError('Capture player settings are missing or out of date; rebuild the current player')
    if output.exists():raise FileExistsError('Keep prior captures and select a new output')
    manifest=root/spec['manifest']
    if limit_cases is not None:
        if limit_cases<=0:raise ValueError('Limit must be positive')
        cfg=read_json(manifest);cfg['cases']=cfg['cases'][:limit_cases]
        manifest=output.parent/(output.name+'_limited_manifest.json');write_json(manifest,cfg)
    args=[str(player),'-force-d3d11','-screen-fullscreen','0','-captureOutput',str(output.resolve()),
        '-captureManifest',str(manifest.resolve()),'-captureSplit','validation' if profile=='base_validation' else 'training',
        '-captureTeacherSamples','128','-captureTeacherMaxSamples','2048','-logFile',str(output.parent/(output.name+'.log'))]
    startup=subprocess.STARTUPINFO();startup.dwFlags|=subprocess.STARTF_USESHOWWINDOW;startup.wShowWindow=0
    process=subprocess.run(args,cwd=root,startupinfo=startup)
    if process.returncode or not (output/'complete.json').is_file():raise RuntimeError('Capture did not complete; keep its log and partial data')
    shutil.copy2(render_settings,output/'capture_render_settings.json')
    from .capture_audit import audit_capture
    audit=audit_capture(output,'validation' if profile=='base_validation' else 'training')
    result=dict(completed=True,profile=profile,command=args,manifest_sha256=sha256(manifest),
        complete=read_json(output/'complete.json'),audit=audit,limited=limit_cases is not None,
        capture_render_settings_sha256=sha256(render_settings),player_sha256=sha256(player))
    write_json(output/'execution.json',result);return result
