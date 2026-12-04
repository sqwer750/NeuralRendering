"""Validate a built wheel against an independent project copy with no history directory."""
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT=next(p for p in [Path.cwd(),*Path(__file__).resolve().parents]
          if (p/'neural_shadow/pyproject.toml').is_file())


def main():
    isolated=ROOT/'output/v14/isolated_project_release_check'
    isolated.mkdir(parents=True,exist_ok=False)
    for relative in ['neural_shadow/src','neural_shadow/configs','neural_shadow/models','neural_shadow/tests',
                     'neural_shadow/datasets/v14/queries','neural_shadow/datasets/v14/validation',
                     'Packages/com.portfolio.neural-shadow']:
        shutil.copytree(ROOT/relative,isolated/relative,ignore=shutil.ignore_patterns('__pycache__'))
    for relative in ['neural_shadow/pyproject.toml','neural_shadow/requirements.lock']:
        target=isolated/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
    (isolated/'tmp').mkdir()
    optional=isolated/'neural_shadow/models/v14_small/reference_bootstrap.pt'
    if not optional.resolve().is_relative_to(isolated.resolve()):raise ValueError('Outside isolated copy')
    if optional.exists():optional.unlink()
    assert not optional.exists()
    assert not (isolated/'research_archive').exists()
    wheel=next((ROOT/'output/v14/wheel_final').glob('*.whl'))
    code="""import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import neural_shadow
assert '.whl' in neural_shadow.__file__,neural_shadow.__file__
from neural_shadow.v14.validation import validate_model_identity,validate_input_manifest,validate_source_boundary
root=Path(sys.argv[2])
result=dict(package=neural_shadow.__file__,model=validate_model_identity(root),inputs=validate_input_manifest(root),sources=validate_source_boundary(root))
assert all(result[k]['passed'] for k in ['model','inputs','sources'])
print(json.dumps(result))
"""
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(wheel),str(isolated)],cwd=isolated,text=True,capture_output=True)
    checks=[dict(name='built_wheel_without_history',returncode=result.returncode,output=result.stdout,error=result.stderr)]
    code="import sys,unittest;sys.path.insert(0,sys.argv[1]);suite=unittest.defaultTestLoader.discover('neural_shadow/tests');result=unittest.TextTestRunner(verbosity=2).run(suite);raise SystemExit(not result.wasSuccessful())"
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(wheel)],cwd=isolated,text=True,capture_output=True)
    checks.append(dict(name='wheel_regressions_without_history',returncode=result.returncode,output=result.stdout,error=result.stderr))
    report=dict(passed=all(c['returncode']==0 for c in checks),project=str(isolated),
        archive_present=False,historical_initializer_present=False,
        copy_policy='Independent regular files; no links to the original project or archive',checks=checks)
    target=ROOT/'neural_shadow/artifacts/v14/archive_independence.json';target.write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(dict(passed=report['passed'],checks=[dict(name=c['name'],returncode=c['returncode']) for c in checks])))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
