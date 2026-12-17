"""Resume protocol fixtures only: saved GET is reference, first new method POST."""
import http.cookiejar
from pathlib import Path
import tempfile
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.synthetic import archive,Response,Opener
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.transport import Transport,Stop
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.contract import TOTAL_LIMIT,URL
from .driver import post,restore


def transport(directory,responses):
    root=Path(directory);raw=root/'new';raw.mkdir()
    opener=Opener(responses);t=Transport(raw,opener)
    t.log=[dict(slot=1,method='GET',bytes=282102,evidence_kind='REFERENCE_OLD_GET_NOT_REISSUED')]
    t.total=282102
    return t,opener


def main():
    for redirect in (False,True):
        with tempfile.TemporaryDirectory() as directory:
            responses=[Response(200,archive())] if not redirect else [Response(302,b'',location='/download/artifact.zip'),Response(200,archive())]
            t,opener=transport(directory,responses)
            original=Path(directory)/'old_cookie_jar.txt'
            jar=http.cookiejar.MozillaCookieJar(str(original));jar.save(ignore_discard=True,ignore_expires=True)
            before=original.read_bytes();assert restore(t,original)['anonymous_cookie_context_restored']
            value=post(t)
            assert not value['numeric_values_parsed'] and len(opener.requests)==1+int(redirect)
            assert opener.requests[0].get_method()=='POST' and all(r.get_method()!='GET' for r in opener.requests[:1])
            assert len(t.log)<=3 and t.total<=TOTAL_LIMIT and original.read_bytes()==before
    for bad in (None,'/graph/%73ave.php','https://other.invalid/file.zip'):
        with tempfile.TemporaryDirectory() as directory:
            responses=[Response(303,b'')] if bad is None else [Response(302,b'',location=bad)]
            t,opener=transport(directory,responses)
            try:post(t)
            except (Stop,AssertionError):pass
            else:raise AssertionError('unsupported redirect must STOP')
            assert len(opener.requests)==1
    with tempfile.TemporaryDirectory() as directory:
        t,opener=transport(directory,[])
        try:restore(t,Path(directory)/'missing.txt')
        except Stop:pass
        else:raise AssertionError('unavailable context STOP without fresh GET')
        assert not opener.requests and t.total==282102
    for kind in ('unreadable','all_expired','mixed_expired'):
        with tempfile.TemporaryDirectory() as directory:
            t,opener=transport(directory,[]); old=Path(directory)/'oldjar.txt'
            if kind=='unreadable':old.write_bytes(b'NOT_A_COOKIE_JAR')
            else:
                import time
                jar=http.cookiejar.MozillaCookieJar(str(old))
                for i,expiry in enumerate(([int(time.time())-3600] if kind=='all_expired' else [int(time.time())-3600,int(time.time())+3600])):
                    cookie=http.cookiejar.Cookie(0,'fixture'+str(i),'ARTIFICIAL',None,False,'alfred.stlouisfed.org',True,False,'/',True,True,expiry,False,None,None,{})
                    jar.set_cookie(cookie)
                jar.save(ignore_discard=True,ignore_expires=True)
            try:restore(t,old)
            except Stop:pass
            else:raise AssertionError('unreadable/all-or-part expired context STOP')
            assert not opener.requests
    print('PASS: VXV same-context continuation/old GET budget/POST-first/max3/no fresh GET/no retry; HTTP0/numeric0')


if __name__=='__main__':main()
