"""Artificial anonymous context restoration, never actual cookie values."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import http.cookiejar,time
from ..source_alfred_bulk_civil_recovery.context import restore


def run():
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        def session(name):return SimpleNamespace(jar=http.cookiejar.MozillaCookieJar(str(t/(name+'.new'))))
        missing=session('missing');assert restore(missing,t/'absent')=='FRESH_FORM_REQUIRED_MISSING_CONTEXT'
        broken=t/'broken';broken.write_text('broken')
        assert restore(session('bad'),broken)=='FRESH_FORM_REQUIRED_UNREADABLE_CONTEXT'
        empty=t/'empty';http.cookiejar.MozillaCookieJar(str(empty)).save(ignore_discard=True,ignore_expires=True)
        assert restore(session('empty'),empty)=='RESTORED_ANONYMOUS_CONTEXT'
        jar=http.cookiejar.MozillaCookieJar(str(t/'mixed'))
        for name,expiry in (('live',int(time.time())+600),('expired',int(time.time())-600)):
            cookie=http.cookiejar.Cookie(0,name,'DUMMY_PRIVATE',None,False,'alfred.stlouisfed.org',False,False,
                '/',True,True,expiry,False,None,None,{})
            jar.set_cookie(cookie)
        jar.save(ignore_discard=True,ignore_expires=True)
        target=session('mixed')
        assert restore(target,t/'mixed')=='FRESH_FORM_REQUIRED_EXPIRED_CONTEXT' and not list(target.jar)
    return dict(passed=True,missing_or_unreadable_or_expired_requires_fresh_form=True,
        valid_empty_context_restored=True,actual_cookie_reads=False,HTTP_requests=0)


if __name__=='__main__':print(run())
