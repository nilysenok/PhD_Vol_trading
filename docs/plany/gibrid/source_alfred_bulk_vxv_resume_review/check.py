"""Independent resume guards/context/budget fixtures. No actual HTTP or numeric rows."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import http.cookiejar,json,hashlib,socket,sys
from ..source_alfred_bulk_vxv_resume import driver as D
from ..source_alfred_bulk_vxv_resume.synthetic import transport
from ..source_alfred_bulk_vxv_pilot.synthetic import Response,archive
from ..source_alfred_bulk_vxv_pilot.transport import Stop
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3]
FILES=[D.ROOT/n for n in ('PLAN.md','driver.py','synthetic.py')]+[D.OLD/'contract.py',D.OLD/'transport.py',D.ROOT.parent/'source_alfred_bulk_vxv_label/input_bindings.json']

def denied(fn):
    try:fn()
    except (AssertionError,Stop,SystemExit):return
    raise AssertionError('unsafe resume accepted')

def cookie(expiry,name):
    return http.cookiejar.Cookie(0,name,'DUMMY',None,False,'alfred.stlouisfed.org',False,False,'/',True,True,expiry,expiry is None,None,None,{})

def run():
    with patch.object(socket.socket,'connect',side_effect=AssertionError('network forbidden')):
        sha={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in FILES}
        verdict=dict(passed=True,network_calls=0,source_sha256=sha);review=HERE/'validation.json'
        original_bytes=Path.read_bytes;original_text=Path.read_text
        def fake_seal(data,bad=None):
            blob=json.dumps(data).encode()
            def read_bytes(p):return blob if p==review else original_bytes(p)
            def read_text(p,*args,**kwargs):return blob.decode() if p==review else original_text(p,*args,**kwargs)
            def git(args,**kwargs):
                assert args[:2]==['git','show'];p=REPO/args[2][5:]
                return b'CHANGED' if p==bad else read_bytes(p)
            with patch.object(Path,'read_bytes',read_bytes),patch.object(Path,'read_text',read_text),patch('subprocess.check_output',git):D.sealed()
        fake_seal(verdict)
        for p in FILES+[review]:denied(lambda p=p:fake_seal(verdict,p))
        denied(lambda:fake_seal({**verdict,'passed':False}));denied(lambda:fake_seal({**verdict,'network_calls':1}))
        denied(lambda:fake_seal({**verdict,'source_sha256':{**sha,str(FILES[0].relative_to(REPO)):'bad'}}))
        with patch.object(sys,'argv',['driver']),patch.object(D,'Transport',side_effect=AssertionError('transport before root flag')):denied(D.main)
        old,binding=D.inputs();assert old['request_count']==1 and old['requests'][0]['method']=='GET'
        for entries in ([],[cookie(None,'session')]):
            with TemporaryDirectory() as tmp:
                t,opener=transport(tmp,[Response(200,archive())]);path=Path(tmp)/'old.txt';jar=http.cookiejar.MozillaCookieJar(str(path))
                for c in entries:jar.set_cookie(c)
                jar.save(ignore_discard=True,ignore_expires=True);before=path.read_bytes();D.restore(t,path);D.post(t)
                assert len(opener.requests)==1 and opener.requests[0].get_method()=='POST' and t.total==282102+t.log[-1]['bytes']
                assert path.read_bytes()==before
        for mode in ('missing','unreadable','expired','mixed'):
            with TemporaryDirectory() as tmp:
                t,opener=transport(tmp,[]);path=Path(tmp)/'old.txt'
                if mode=='unreadable':path.write_text('BAD COOKIE FILE')
                elif mode!='missing':
                    jar=http.cookiejar.MozillaCookieJar(str(path));jar.set_cookie(cookie(1,'expired'))
                    if mode=='mixed':jar.set_cookie(cookie(None,'live'))
                    jar.save(ignore_discard=True,ignore_expires=True)
                denied(lambda:D.restore(t,path));assert not opener.requests and t.total==282102
        for location in ('https://evil.invalid/x','/graph/%73ave.php','/artifact?action=publish'):
            with TemporaryDirectory() as tmp:
                t,opener=transport(tmp,[Response(302,b'',location=location)])
                denied(lambda:D.post(t));assert len(opener.requests)==1
        return dict(passed=True,network_calls=0,numeric_values_parsed=False,source_model_admission=False,predictor_admission=False,final_admission=False,source_sha256=sha,POST_first=True,old_GET_referenced_not_reissued=True,old_GET_bytes=282102,maximum_total_requests=3,context_failures_no_GET=True,mixed_expired_STOP=True,original_STOP_retained=True)

if __name__=='__main__':
    result=run();out=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(out.read_text())==result
    else:out.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent VXV resume preparation; HTTP0/numeric0')
