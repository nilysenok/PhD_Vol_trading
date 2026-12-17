"""Fresh entrypoint denial with an explicit false-auth fixture; no model imports."""
import subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[4]


def run():
    script=r'''
import builtins,runpy,sys,json
from pathlib import Path
from unittest.mock import patch
old_import=builtins.__import__;old_read=Path.read_text
blocked=('numpy','pandas','pyarrow','screen591','a1_native840','a1_quotes840','a1_process840','a1_head840')
def no_model(name,*a,**k):
    if any(v in name for v in blocked):raise AssertionError('model imported before purpose: '+name)
    return old_import(name,*a,**k)
def read(path,*a,**k):
    if str(path).endswith('prospective_840_A1/READ_AUTH.json'):return json.dumps(dict(scope='A1_OWN_RAW_DEV_ONLY',read_allowed=False))
    return old_read(path,*a,**k)
sys.argv=['a1_screen840','--run'];builtins.__import__=no_model
try:
    with patch.object(Path,'read_text',read):
        try:runpy.run_module('models_v2.gl3v.gibrid.a1_screen840',run_name='__main__')
        except ValueError as exc:assert str(exc)=='A1_PROCESS_READ_NOT_GRANTED'
        else:raise AssertionError('false grant accepted')
finally:builtins.__import__=old_import
print('PASS: fresh actual entrypoint stops before native/source/model imports')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',script],cwd=REPO,capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)
    return dict(passed=True,fresh_entrypoint_false_grant=True,source_model_numpy_imports=0,actual_source_reads=0)


if __name__=='__main__':print(run())
