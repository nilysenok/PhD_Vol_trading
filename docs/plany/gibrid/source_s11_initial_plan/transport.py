"""One direct HTTPS GET with bounded captured bytes; no redirects/retries/auth."""


def fetch(url,limit):
    import http.client
    import ssl
    from urllib.parse import urlsplit
    from .guard import need
    parts=urlsplit(url)
    need(parts.scheme=='https' and parts.netloc=='www.federalreserve.gov' and
        not(parts.username or parts.password or parts.query or parts.fragment),'TRANSPORT_URL')
    responses=[]
    class HeaderLimit(Exception):pass
    class Capture:
        def __init__(self,stream):self.stream=stream;self.lines=[];self.size=0;self.active=True
        def readline(self,*args):
            if not self.active:return self.stream.readline(*args)
            left=64000-self.size
            if left<=0:raise HeaderLimit('HEADER_BYTES')
            requested=args[0] if args and args[0]>=0 else left
            value=self.stream.readline(min(requested,left));self.lines.append(value);self.size+=len(value)
            if self.size==64000 and not value.endswith(b'\n'):raise HeaderLimit('HEADER_BYTES')
            return value
        def __getattr__(self,key):return getattr(self.stream,key)
    class Response(http.client.HTTPResponse):
        def begin(self):
            responses.append(self);self.fp=Capture(self.fp);capture=self.fp
            try:super().begin()
            finally:self.raw_headers=b''.join(capture.lines);capture.active=False
    connection=http.client.HTTPSConnection(parts.netloc,timeout=60,context=ssl.create_default_context())
    connection.response_class=Response
    try:
        connection.request('GET',parts.path,headers={'Accept':'text/html','Accept-Encoding':'identity',
            'User-Agent':'G006-S11-initial-plan-source-only/1.0'})
        try:response=connection.getresponse()
        except (HeaderLimit,http.client.HTTPException,TimeoutError,OSError):
            if not responses:raise
            return 0,'',responses[-1].raw_headers,b'',False
        headers=response.raw_headers;declared=response.length;incomplete=False
        try:body=b'' if declared is not None and declared>limit else response.read(limit)
        except http.client.IncompleteRead as exc:
            pieces=[];seen=set();cursor=exc
            while isinstance(cursor,http.client.IncompleteRead) and id(cursor) not in seen:
                seen.add(id(cursor));pieces.append(cursor.partial)
                cursor=cursor.__cause__ or cursor.__context__
            body=b''.join(pieces)[:limit];incomplete=True
        except (TimeoutError,OSError):body=b'';incomplete=True
        if declared is not None:complete=declared<=limit and len(body)==declared
        else:complete=len(body)<limit or response.isclosed()
        return response.status,response.getheader('Content-Type',''),headers,body,complete and not incomplete
    finally:connection.close()
