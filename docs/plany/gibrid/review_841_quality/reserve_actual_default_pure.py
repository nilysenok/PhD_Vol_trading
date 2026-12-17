"""Fresh invented-closed authorization denies before any numerical import."""
import subprocess,sys

def check():
    program=r'''
import builtins
old=builtins.__import__
def deny(name,*args,**kwargs):
    if any(n in name for n in ('numpy','pandas','pyarrow','reserve_actual_inputs','reserve_actual_tables','reserve_actual_t')):raise AssertionError('decoder before gate:'+name)
    return old(name,*args,**kwargs)
builtins.__import__=deny
from docs.plany.gibrid.review_841_quality import reserve_actual as A,reserve_actual_gate as G
G.read=lambda p:dict(scope=G.SCOPE,read_allowed=False,quality_allowed=False,current_Y_allowed=False,raw_t_diagnostic_allowed=False)
try:A.run()
except ValueError as exc:assert str(exc)=='RESERVE_QUALITY841_NOT_GRANTED'
else:raise AssertionError('closed grant accepted')
print('CLOSED_GATE_BEFORE_ALL_DECODERS')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',program],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr);assert result.stdout.strip()=='CLOSED_GATE_BEFORE_ALL_DECODERS'
    return dict(passed=True,fresh_interpreter=True,invented_closed_auth=True,actual_decoders=0)
if __name__=='__main__':print(check())
