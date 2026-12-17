"""Bounded ordinary anonymous-session HTTP. Never auto-follows redirects/retries."""
from hashlib import sha256
import http.cookiejar
import json
from pathlib import Path
import time
from urllib.parse import parse_qsl, urlsplit
import urllib.error
import urllib.request
from .contract import FORM_LIMIT, ZIP_LIMIT, REDIRECT_LIMIT, TOTAL_LIMIT, same_origin


class Stop(Exception):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Transport:
    def __init__(self, raw, opener=None):
        self.raw=Path(raw); self.raw.mkdir(exist_ok=True)
        self.jar=http.cookiejar.MozillaCookieJar(str(self.raw/'anonymous_cookies.txt'))
        self.opener=opener or urllib.request.build_opener(NoRedirect(),urllib.request.HTTPCookieProcessor(self.jar))
        self.log=[]; self.total=0

    def request(self, method, url, data=None, artifact=False):
        if len(self.log)>=3 or not same_origin(url): raise Stop('request count/origin')
        if self.total>=TOTAL_LIMIT: raise Stop('aggregate body cap')
        if method not in ('GET','POST'): raise Stop('method')
        slot=len(self.log)+1
        rec=dict(slot=slot,method=method,path='[OPAQUE_ARTIFACT_PATH]' if artifact else urlsplit(url).path,
            path_sha256=sha256(urlsplit(url).path.encode()).hexdigest(),
            query_field_names=sorted(k for k,v in parse_qsl(urlsplit(url).query)),
            status=None,bytes=0,body_sha256=None,error_type=None)
        self.log.append(rec)
        req=urllib.request.Request(url,data=data,method=method)
        if data is not None: req.add_header('Content-Type','application/x-www-form-urlencoded')
        started=time.monotonic(); body=bytearray(); response=None; headers={}
        try:
            try: response=self.opener.open(req,timeout=30)
            except urllib.error.HTTPError as error: response=error
            status=response.code; headers=dict(response.headers.items()); rec['status']=status
            final_url=response.geturl()
            rec['final_url_matches_requested']=final_url==url
            if final_url!=url: raise Stop('unrequested final URL; no automatic redirects allowed')
            cap=REDIRECT_LIMIT if method=='POST' and status==302 else (ZIP_LIMIT if method=='POST' or artifact else FORM_LIMIT)
            rec['body_cap']=cap
            while len(body)<cap+1:
                remaining=30-(time.monotonic()-started)
                if remaining<=0: raise TimeoutError('request deadline')
                socket=getattr(getattr(getattr(response,'fp',None),'raw',None),'_sock',None)
                if socket is not None: socket.settimeout(remaining)
                reader=getattr(response,'read1',response.read)
                available=TOTAL_LIMIT-self.total
                if available<=0: raise Stop('aggregate exhausted before EOF/sentinel')
                chunk=reader(min(65536,cap+1-len(body),available))
                if not chunk: break
                body.extend(chunk); self.total+=len(chunk)
                if self.total>TOTAL_LIMIT: raise Stop('aggregate body cap')
            length=headers.get('Content-Length',headers.get('content-length'))
            if length is not None and (not length.isdigit() or int(length)!=len(body)):
                raise Stop('incomplete or inconsistent Content-Length')
            rec['oversize']=len(body)>cap
            if rec['oversize']: raise Stop('body cap including rejection sentinel')
            rec['content_type']=headers.get('Content-Type',headers.get('content-type','')).lower()
        except Exception as error:
            partial=getattr(error,'partial',b'')
            if partial:
                room=max(0,min(TOTAL_LIMIT-self.total,rec.get('body_cap',FORM_LIMIT)+1-len(body)))
                body.extend(partial[:room]); self.total+=min(len(partial),room)
            rec['error_type']=type(error).__name__
            raise Stop(type(error).__name__) from None
        finally:
            if response is not None: response.close()
            rec.update(bytes=len(body),body_sha256=sha256(body).hexdigest(),elapsed_seconds=time.monotonic()-started)
            (self.raw/f'{slot}.body').write_bytes(body)
            (self.raw/f'{slot}.headers.json').write_text(json.dumps(headers,sort_keys=True,indent=2)+'\n')
            (self.raw/f'{slot}.request.json').write_text(json.dumps(dict(url=url,method=method,payload_sha256=sha256(data).hexdigest() if data else None),sort_keys=True,indent=2)+'\n')
            self.jar.save(ignore_discard=True,ignore_expires=True)
        return dict(status=rec['status'],headers=headers,body=bytes(body),url=url,record=rec)
