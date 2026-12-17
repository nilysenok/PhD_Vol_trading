"""Independent fake-metadata purpose gates. No actual source/model/np.load calls."""
from pathlib import Path
from unittest.mock import patch
import sys,json,ast
DOC=Path(__file__).resolve().parents[1]/'civil_provider_dev'
sys.path.insert(0,str(DOC));import guard as G

def denied(fn):
    try:fn()
    except G.Stop:return
    raise AssertionError('unsafe purpose admitted')

def check():
    auth=json.loads((DOC/'READ_AUTH.json').read_text());assert auth['read_allowed'] is False
    review=json.loads((DOC/'SOURCE_REVIEW.json').read_text());assert review['read_allowed'] is False
    lock=json.loads((DOC/'SOURCE_CODE_LOCK.json').read_text());events=[]
    ready={**auth,'read_allowed':True};verdict={**review,'source_code_review_passed':True,'read_allowed':True,'authorization_sha256':'auth','source_code_lock_sha256':'lock'}
    def run(a=ready,v=verdict,changed=None):
        def text(path,*args,**kwargs):
            if path==DOC/'READ_AUTH.json':return json.dumps(a)
            if path==DOC/'SOURCE_CODE_LOCK.json':return json.dumps(lock)
            if path==G.ROOT/auth['independent_verdict']:return json.dumps(v)
            if str(path).endswith('own_lj_dev/SOURCE_CODE_LOCK.json'):return json.dumps([dict(path='fake'+str(i),sha256='s') for i in range(52)])
            raise AssertionError('unexpected metadata read:'+str(path))
        def digest(path):
            if changed==path:return 'changed'
            if path==DOC/'READ_AUTH.json':return 'auth'
            if path==DOC/'SOURCE_CODE_LOCK.json':return 'lock'
            relative=str(path.relative_to(G.ROOT))
            return lock['files'].get(relative,lock['sealed_dependencies'].get(relative,'s'))
        def frozen(path):events.append(path)
        with patch.object(Path,'read_text',text),patch.object(G,'digest',digest),patch.object(G,'frozen',frozen),patch.object(G.subprocess,'check_output',return_value='gl3-v-gibrid\n'):
            permit=G.preflight();G.require(permit);return permit
    run();assert events[0]==DOC/'READ_AUTH.json' and events[1]==DOC/'SOURCE_CODE_LOCK.json'
    for key in ('metrics_allowed','final_panels_allowed','oracle_as_input_allowed'):denied(lambda key=key:run({**ready,key:True}))
    denied(lambda:run({**ready,'read_allowed':False}));denied(lambda:run({**ready,'endpoints':['2019-12-31']}))
    denied(lambda:run({**ready,'availability_kind':'REAL_HISTORICAL_CLOCK'}));denied(lambda:run(v={**verdict,'authorization_sha256':'wrong'}))
    denied(lambda:run(v={**verdict,'source_code_lock_sha256':'wrong'}));denied(lambda:run(v={**verdict,'source_code_review_passed':False}))
    denied(lambda:run(changed=G.ROOT/next(iter(lock['files']))));denied(lambda:G.require(None))
    permit=G.Permit(ready['scope'],'lock',G.TOKEN)
    with patch.object(G,'preflight',side_effect=G.Stop('REVOKED')):denied(lambda:G.require(permit))
    with patch.object(G,'preflight',return_value=G.Permit(ready['scope'],'new-lock',G.TOKEN)):denied(lambda:G.require(permit))
    tree=ast.parse((DOC/'adapter.py').read_text());runtime=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='runtime')
    assert isinstance(runtime.body[0],ast.Expr) and runtime.body[0].value.func.id=='require'
    assert all(n.lineno>runtime.body[0].lineno for n in ast.walk(runtime) if isinstance(n,(ast.Import,ast.ImportFrom)))
    out=dict(passed=True,pure_only=True,current_read_allowed=False,actual_source_imports=0,historical_values_read=0,AUTH_before_LOCK_before_paths=True,forbidden_scopes_denied=True,permit_revalidated=True)
    Path(__file__).with_name('guard_validation.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS independent civil DEV purpose gates, fake metadata only')

if __name__=='__main__':check()
