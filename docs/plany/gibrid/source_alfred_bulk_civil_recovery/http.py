"""One-worker anonymous cookie session; shared durable request/byte budget."""
from hashlib import sha256
import http.cookiejar,json,os,time
from pathlib import Path
from urllib.parse import urlsplit,parse_qsl
import urllib.request,urllib.error
from docs.plany.gibrid.source_alfred_bulk_pilot.transport import NoRedirect
from .spec import url,FORM_CAP,ZIP_CAP,REDIRECT_CAP
from .journal import once


def sanitized_reason(error):
    reason=getattr(error,'reason',None)
    out=dict(exception_type=type(error).__name__,reason_type=type(reason).__name__)
    for key in ('errno','verify_code'):
        value=getattr(reason,key,None)
        if isinstance(value,int):out[key]=value
    if isinstance(reason,str):out['reason_text_sha256']=sha256(reason.encode()).hexdigest()
    return out


class Session:
    def __init__(self,series,store,stop_event,opener=None):
        self.series,self.store,self.stop_event=series,store,stop_event
        self.raw=store.root/'local_raw'/series;self.raw.mkdir(parents=True,exist_ok=True)
        self.jar=http.cookiejar.MozillaCookieJar(str(self.raw/'anonymous_cookies.txt'))
        self.opener=opener or urllib.request.build_opener(NoRedirect(),urllib.request.HTTPCookieProcessor(self.jar))

    def request(self,reservation,request_id,method,target,data=None,artifact=False):
        assert not self.stop_event.is_set(),'STOP before new HTTP'
        a,b=urlsplit(url(self.series)),urlsplit(target)
        assert (a.scheme,a.netloc)==(b.scheme,b.netloc) and not b.username and not b.password and not b.fragment
        maximum=ZIP_CAP+1 if method=='POST' or artifact else FORM_CAP+1
        self.store.request(reservation,request_id,maximum)
        record=dict(request_id=request_id,method=method,request_path='[OPAQUE_ARTIFACT_PATH]' if artifact else b.path,
            path_sha256=sha256(b.path.encode()).hexdigest(),query_field_names=sorted(k for k,v in parse_qsl(b.query)),
            status=None,bytes=0,error_type=None)
        req=urllib.request.Request(target,data=data,method=method)
        if data is not None:req.add_header('Content-Type','application/x-www-form-urlencoded')
        once(self.raw/(request_id+'.request.json'),dict(url=target,method=method,payload_sha256=sha256(data).hexdigest() if data else None))
        headers={};response=None;started=time.monotonic();body=bytearray()
        raw_path=self.raw/(request_id+'.body')
        try:
            with raw_path.open('xb') as raw:
                try:response=self.opener.open(req,timeout=30)
                except urllib.error.HTTPError as error:response=error
                headers=dict(response.headers.items());record['status']=response.code
                once(self.raw/(request_id+'.headers.json'),headers)
                assert response.geturl()==target,'unrequested final URL'
                cap=REDIRECT_CAP if method=='POST' and response.code==302 else maximum-1
                record['body_cap']=cap
                while len(body)<cap+1:
                    remaining=30-(time.monotonic()-started);assert remaining>0,'request deadline'
                    sock=getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
                    if sock is not None:sock.settimeout(remaining)
                    size=min(65536,cap+1-len(body));reader=getattr(response,'read1',response.read)
                    try:chunk=reader(size)
                    except Exception as error:
                        partial=getattr(error,'partial',b'')
                        assert len(partial)<=size,'unexpected oversized partial'
                        if partial:
                            raw.write(partial);raw.flush();os.fsync(raw.fileno());body.extend(partial);self.store.consume(reservation,len(partial))
                        raise
                    if not chunk:break
                    raw.write(chunk);raw.flush();os.fsync(raw.fileno());body.extend(chunk);self.store.consume(reservation,len(chunk))
                assert len(body)<=cap,'body cap sentinel'
                length=headers.get('Content-Length',headers.get('content-length'))
                assert length is None or (length.isdigit() and int(length)==len(body)),'incomplete Content-Length'
                record['content_type']=headers.get('Content-Type',headers.get('content-type','')).lower()
        except BaseException as error:
            record['error_type']=type(error).__name__
            record['sanitized_reason']=sanitized_reason(error)
            self.stop_event.set();self.store.stop()
            raise
        finally:
            if response is not None:response.close()
            self.jar.save(ignore_discard=True,ignore_expires=True)
            record.update(bytes=len(body),body_sha256=sha256(body).hexdigest(),elapsed_seconds=time.monotonic()-started)
            once(self.store.root/'http_results'/(request_id+'.json'),record)
        return dict(status=record['status'],headers=headers,body=bytes(body),record=record,raw_path=str(raw_path))
