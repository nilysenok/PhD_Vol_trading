"""Fresh HEAD default denial before input/lineage or numerical imports."""
from pathlib import Path
import subprocess,sys

def check():
    snapshot=(Path(__file__).parent/'reserve_head_guard_DEFAULT_AUTH.json').read_text()
    program='AUTH_SNAPSHOT='+repr(snapshot)+'\n'+r'''
import builtins
from pathlib import Path
oldread=Path.read_text
Path.read_text=lambda p,*a,**k: AUTH_SNAPSHOT if p.name=='HEAD_READ_AUTH.json' else oldread(p,*a,**k)
old=builtins.__import__
def deny(name,*args,**kwargs):
    if any(n in name for n in ('numpy','pandas','pyarrow','options_guard841','options_lineage841','options_head841')):
        raise AssertionError('HEAD dependency before default grant:'+name)
    return old(name,*args,**kwargs)
builtins.__import__=deny
from models_v2.gl3v.gibrid import options_head_guard841 as G
try:G.preflight()
except ValueError as exc:assert str(exc)=='OPTIONS841_HEAD_FIT_NOT_GRANTED'
else:raise AssertionError('HEAD default allowed')
print('HEAD_DEFAULT_DENIED_BEFORE_INPUT_LABEL_READERS')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',program],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)
    assert result.stdout.strip()=='HEAD_DEFAULT_DENIED_BEFORE_INPUT_LABEL_READERS'
    return dict(passed=True,fresh_interpreter=True,before_input_numerical_source_imports=True,actual_arrays=0,actual_labels=0)
if __name__=='__main__':print(check())
