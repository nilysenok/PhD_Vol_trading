"""Official single-request HTTP transport, inaccessible without root admission."""
from datetime import datetime,timezone
from http.client import IncompleteRead
import hashlib
from .contract import MAX_BODY,require,key,url,load_plan
from .admission import authorize


def bounded_read(stream):
    try:return stream.read(MAX_BODY+1),None,{}
    except IncompleteRead as e:
        partial=e.partial or b''
        return partial[:MAX_BODY+1],'IncompleteRead',dict(
            partial_bytes_reported=len(partial),partial_sha256=hashlib.sha256(partial).hexdigest(),
            partial_capture_capped=len(partial)>MAX_BODY+1,incomplete_expected_remaining=e.expected)

class HTTPTransport:
    def __init__(self,admission_path):
        self.admission=authorize(admission_path)
        self.rows={key(r):r for r in load_plan() if r['action']=='PROPOSED_NEW_REQUEST'}
    def __call__(self,row):
        require(key(row) in self.rows and row==self.rows[key(row)],'HTTP key outside exact frozen new requests')
        import urllib.request
        import urllib.error
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,req,fp,code,msg,headers,newurl):return None
        requested=url(row);started=datetime.now(timezone.utc).isoformat()
        status=None;final=requested;headers={};body=b'';error=None;details={}
        try:
            with urllib.request.build_opener(NoRedirect()).open(requested,timeout=30) as f:
                status,final,headers=f.status,f.url,dict(f.headers)
                body,error,details=bounded_read(f)
        except urllib.error.HTTPError as e:
            status,final,headers=e.code,e.url,dict(e.headers)
            try:
                body,read_error,details=bounded_read(e)
                error='HTTPError'+('/'+read_error if read_error else '')
            except Exception as read_failure:error='HTTPError/'+type(read_failure).__name__
            finally:e.close()
        except Exception as e:error=type(e).__name__
        return dict(requested_url=requested,final_url=final,status=status,headers=headers,body=body,
            error=error,started_utc=started,received_utc=datetime.now(timezone.utc).isoformat(),**details)
