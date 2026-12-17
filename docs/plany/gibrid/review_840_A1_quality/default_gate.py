"""Fresh interpreter default denial before numpy/pandas/model/source imports."""
import subprocess,sys,json
from pathlib import Path

def check():
    snapshot=(Path(__file__).parent/'DEFAULT_QUALITY_READ_AUTH.json').read_text()
    program='AUTH_SNAPSHOT='+repr(snapshot)+'\n'+r'''
import builtins,sys
from pathlib import Path
original_read=Path.read_text
def metadata(path,*args,**kwargs):
    if path.name=='QUALITY_READ_AUTH.json':return AUTH_SNAPSHOT
    return original_read(path,*args,**kwargs)
Path.read_text=metadata
old=builtins.__import__
def guarded(name,*args,**kwargs):
    if name.split('.')[0] in ('numpy','pandas') or any(part in name for part in ('screen591','a1_quality_io840','pair591','a1_native840')):
        raise AssertionError('reader/model import before QUALITY authorization:'+name)
    return old(name,*args,**kwargs)
builtins.__import__=guarded
from models_v2.gl3v.gibrid import a1_evaluate840 as E
try:E.run()
except ValueError as exc:
    assert str(exc)=='A1_QUALITY_READ_NOT_GRANTED',str(exc)
else:raise AssertionError('default quality released')
print('DEFAULT_QUALITY_DENIED_BEFORE_READERS')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',program],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr)
    assert result.stdout.strip()=='DEFAULT_QUALITY_DENIED_BEFORE_READERS'
    return dict(passed=True,fresh_interpreter=True,denied_before_numpy_pandas_source=True,currentY_reads=0,reference_artifact_reads=0)
if __name__=='__main__':print(check())
