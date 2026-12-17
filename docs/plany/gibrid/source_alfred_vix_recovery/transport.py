"""V2 changes diagnosis/closure only. It imports the unchanged V1 bounded read."""
from datetime import datetime,timezone
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.transport import bounded_read
from .admission import authorize
from .contract import permitted
from .snapshot import load_plan
from .reason import trace

class HTTPTransport:
    def __init__(self,grant):
        self.grant=authorize(grant);self.allowed=permitted();self.plan=load_plan(verify_old=False)
    def __call__(self,row):
        key=C.key(row);C.require(key in self.allowed and self.allowed[key]['row']==row,'V2 HTTP key outside exact schedule')
        if key==self.plan['controlled_retry_key']:
            age=(datetime.now(timezone.utc)-datetime.fromisoformat(self.plan['original_failure_received_utc'])).total_seconds()
            C.require(age>=60,'controlled retry cooldown')
        import urllib.request
        import urllib.error
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,req,fp,code,msg,headers,newurl):return None
        requested=C.url(row);started=datetime.now(timezone.utc).isoformat()
        status=None;final=requested;headers={};body=b'';error=None;details={}
        try:
            with urllib.request.build_opener(NoRedirect()).open(requested,timeout=30) as f:
                status,final,headers=f.status,f.url,dict(f.headers);body,error,details=bounded_read(f)
        except urllib.error.HTTPError as e:
            status,final,headers=e.code,e.url,dict(e.headers);details.update(trace(e))
            try:
                body,read_error,partial=bounded_read(e);details.update(partial)
                error='HTTPError'+('/'+read_error if read_error else '')
            except Exception as failure:error='HTTPError/'+type(failure).__name__;details.update(trace(failure))
            finally:e.close()
        except Exception as e:error=type(e).__name__;details.update(trace(e))
        return dict(requested_url=requested,final_url=final,status=status,headers=headers,body=body,
            error=error,started_utc=started,received_utc=datetime.now(timezone.utc).isoformat(),**details)
