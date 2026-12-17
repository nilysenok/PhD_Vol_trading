"""Fresh default denial before numerical/lineage/provider imports."""
from pathlib import Path
import subprocess,sys

def check():
    snapshot=(Path(__file__).parent/'reserve_input_guard_DEFAULT_AUTH.json').read_text()
    program='AUTH_SNAPSHOT='+repr(snapshot)+'\n'+r'''
import builtins
from pathlib import Path
original=Path.read_text
Path.read_text=lambda p,*a,**k: AUTH_SNAPSHOT if p.name=='INPUT_READ_AUTH.json' else original(p,*a,**k)
old=builtins.__import__
def deny(name,*args,**kwargs):
    if any(s in name for s in ('numpy','pandas','pyarrow','options_lineage841','source_cboe_dated_close_api')):
        raise AssertionError('input import before default grant:'+name)
    return old(name,*args,**kwargs)
builtins.__import__=deny
from models_v2.gl3v.gibrid import options_guard841 as G
try:G.preflight()
except ValueError as exc:assert str(exc)=='OPTIONS841_INPUT_READ_NOT_GRANTED'
else:raise AssertionError('input authorized by default')
print('DEFAULT_INPUT_DENIED_BEFORE_READERS')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',program],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)
    assert result.stdout.strip()=='DEFAULT_INPUT_DENIED_BEFORE_READERS'
    return dict(passed=True,fresh_interpreter=True,before_numerical_lineage_provider_imports=True,actual_arrays=0,source_values=0,JSONL_rows=0)
if __name__=='__main__':print(check())
