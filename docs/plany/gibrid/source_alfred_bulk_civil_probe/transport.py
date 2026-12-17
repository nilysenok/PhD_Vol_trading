"""One read-only request; intent and failure persistence belong to runner."""
from datetime import datetime,timezone
from http.client import IncompleteRead
from ..source_alfred_vix_recovery.reason import trace
from .contract import MAX_BODY,url

def read(stream):
    error=None
    try:raw=stream.read(MAX_BODY+1)
    except IncompleteRead as e:raw=e.partial or b'';error='IncompleteRead'
    if len(raw)>MAX_BODY+1:error=error or 'OversizedTransportRead'
    return raw[:MAX_BODY+1],error,dict(observed_body_bytes=len(raw),body_capture_capped=len(raw)>MAX_BODY+1)

def request(row):
    import urllib.request,urllib.error
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self,*args,**kw):return None
    target=url(row);started=datetime.now(timezone.utc).isoformat()
    body=b'';headers={};status=None;final=target;error=None;reason={};read_detail={}
    try:
        with urllib.request.build_opener(NoRedirect()).open(target,timeout=30) as f:
            status,final,headers=f.status,f.url,dict(f.headers);body,error,read_detail=read(f)
    except urllib.error.HTTPError as e:
        status,final,headers=e.code,e.url,dict(e.headers);reason=trace(e)
        try:body,partial,read_detail=read(e);error='HTTPError'+('/'+partial if partial else '')
        except Exception as x:error='HTTPError/'+type(x).__name__;reason.update(trace(x))
        finally:e.close()
    except Exception as e:error=type(e).__name__;reason=trace(e)
    return dict(requested_url=target,final_url=final,status=status,headers=headers,body=body,error=error,
        started_utc=started,received_utc=datetime.now(timezone.utc).isoformat(),**reason,**read_detail)

class HTTPTransport:
    def __init__(self,grant_path):
        from .admission import authorize
        from .contract import rows
        self.grant=authorize(grant_path)
        phases=('NORMAL','EXTENDED') if self.grant['extended_metadata_diagnostic'] else ('NORMAL',)
        self.allowed=[r for phase in phases for r in rows(phase)]
    def __call__(self,row):
        from ..source_alfred_bulk_parity.metadata import need
        need(row in self.allowed,'row outside explicit probe grant')
        return request(row)
