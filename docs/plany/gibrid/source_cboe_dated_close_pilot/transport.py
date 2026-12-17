"""One fixed public artifact GET; bounded bytes, no redirects/auth/retries."""
from datetime import datetime,timezone
from hashlib import sha256
from http.client import IncompleteRead
from .contract import BODY_CAP,url,need


def read(stream):
    error=None
    try:body=stream.read(BODY_CAP+1)
    except IncompleteRead as e:body=e.partial or b'';error='IncompleteRead'
    observed=len(body)
    if observed>BODY_CAP+1:error=error or 'OversizedTransportRead'
    return body[:BODY_CAP+1],error,dict(observed_body_bytes=observed,body_capture_capped=observed>BODY_CAP+1)


def reason(error):
    cause=getattr(error,'reason',None);out=dict(exception_type=type(error).__name__,reason_type=type(cause).__name__)
    for key in ('errno','verify_code'):
        value=getattr(cause,key,None)
        if isinstance(value,int):out[key]=value
    if isinstance(cause,str):out['reason_text_sha256']=sha256(cause.encode()).hexdigest()
    return out


def request(series):
    import urllib.request,urllib.error
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*a,**k):return None
    target=url(series);started=datetime.now(timezone.utc).isoformat()
    body=b'';headers={};status=None;final=target;error=None;details={}
    try:
        with urllib.request.build_opener(NoRedirect()).open(target,timeout=30) as response:
            status,final,headers=response.status,response.url,dict(response.headers)
            body,error,details=read(response)
    except urllib.error.HTTPError as e:
        status,final,headers=e.code,e.url,dict(e.headers);details.update(reason(e))
        try:body,partial,extra=read(e);details.update(extra);error='HTTPError'+('/'+partial if partial else '')
        except Exception as x:error='HTTPError/'+type(x).__name__;details.update(reason(x))
        finally:e.close()
    except Exception as e:error=type(e).__name__;details.update(reason(e))
    return dict(requested_url=target,final_url=final,status=status,headers=headers,body=body,error=error,
        started_utc=started,received_utc=datetime.now(timezone.utc).isoformat(),**details)


class HTTPTransport:
    def __init__(self,grant_path):
        from .admission import authorize
        from threading import Lock
        self.grant=authorize(grant_path);self.used=set();self.lock=Lock()
    def __call__(self,series):
        need(series in ('VIX','VIX3M'),'outside fixed artifact pair')
        with self.lock:
            need(series not in self.used and len(self.used)<2,'artifact request already consumed')
            self.used.add(series)
        return request(series)
