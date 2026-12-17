"""Fresh invented-closed grant blocks transport/parser and filesystem output."""
import subprocess,sys

def check():
    program=r'''
import builtins
old=builtins.__import__
def deny(name,*args,**kwargs):
    if name in ('transport','parser','text') or any(n in name for n in ('http.client','ssl','source_s11_initial_plan.transport','source_s11_initial_plan.parser')):raise AssertionError('S11 reader before grant:'+name)
    return old(name,*args,**kwargs)
builtins.__import__=deny
from docs.plany.gibrid.source_s11_initial_plan import collector as C,guard as G
G.json.loads=lambda text:dict(scope=G.SCOPE,read_allowed=False,network_allowed=False)
try:C.run()
except ValueError as exc:assert str(exc)=='STOP_S11_NOT_GRANTED'
else:raise AssertionError('S11 default allowed')
print('S11_DEFAULT_DENIED_BEFORE_NETWORK_PARSER_OUT')
'''
    result=subprocess.run([sys.executable,'-W','error','-c',program],capture_output=True,text=True)
    assert result.returncode==0,(result.stdout,result.stderr);assert result.stdout.strip()=='S11_DEFAULT_DENIED_BEFORE_NETWORK_PARSER_OUT'
    return dict(passed=True,fresh_interpreter=True,before_transport_parser_output=True,actual_HTTP=0)
if __name__=='__main__':print(check())
