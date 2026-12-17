"""Real stdlib response grammar over BytesIO fake TLS socket: HTTP zero."""
from io import BytesIO
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from contextlib import ExitStack,redirect_stdout
import io
import json
import argparse
import http.client
import ssl
from . import transport as T,collector as C,guard as G


def check():
    url=G.universe()['documents'][0]['url'];state={'wire':b'','requests':[],'readlimits':[],'header_reads':0}
    class Stream(BytesIO):
        def readinto(self,b):
            state['readlimits'].append(len(b))
            if state.get('timeout'):raise TimeoutError('PURE_BODY_TIMEOUT')
            return super().readinto(b)
        def read(self,n=-1):state['readlimits'].append(n);return super().read(n)
        def readline(self,n=-1):state['header_reads']+=1;return super().readline(n)
    class Socket:
        def makefile(self,*a,**k):return Stream(state['wire'])
    class Connection:
        def __init__(self,host,**kwargs):assert host=='www.federalreserve.gov'
        def request(self,method,path,headers):
            assert method=='GET' and path.startswith('/newsevents/pressreleases/')
            assert not ({k.lower() for k in headers}&{'authorization','cookie','proxy-authorization'})
            state['requests'].append((method,path))
        def getresponse(self):
            self.response=self.response_class(Socket(),method='GET');self.response.begin();return self.response
        def close(self):pass
    def fetch(wire,limit=10,timeout=False):
        state.update(wire=wire,requests=[],readlimits=[],header_reads=0,timeout=timeout)
        with patch.object(http.client,'HTTPSConnection',Connection),patch.object(ssl,'create_default_context',lambda:None):
            result=T.fetch(url,limit)
        assert len(state['requests'])==1 and all(0<=n<=limit for n in state['readlimits'])
        return result
    prefix=b'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n'
    result=fetch(prefix+b'Content-Length: 3\r\n\r\nabc');assert result[3:]==(b'abc',True)
    result=fetch(prefix+b'Content-Length: 3\r\n\r\n');assert result[3:]==(b'',False)
    result=fetch(prefix+b'Content-Length: 3\r\n\r\nabc',timeout=True)
    assert result[2].startswith(b'HTTP/1.1 200 OK') and result[3:]==(b'',False)
    result=fetch(prefix+b'Content-Length: 11\r\n\r\nabcdefghijk');assert result[3:]==(b'',False) and not state['readlimits']
    result=fetch(prefix+b'\r\nabc');assert result[3:]==(b'abc',True)
    result=fetch(prefix+b'\r\nabcdefghij');assert result[3:]==(b'abcdefghij',False)
    result=fetch(prefix+b'Transfer-Encoding: chunked\r\n\r\n5\r\nabc');assert result[3:]==(b'abc',False)
    result=fetch(prefix+b'X-Big: '+b'a'*100000+b'\r\n\r\n');assert len(result[2])<=64000 and not result[4]
    result=fetch(b'HTTP/1.1 302 Found\r\nLocation: https://example.invalid/\r\nContent-Length: 0\r\n\r\n')
    assert result[0]==302 and len(state['requests'])==1
    # Collector keeps partial raw and STOP on first bad response, no second GET.
    permit=dict(scope=G.SCOPE,documents=G.universe()['documents']);calls=[]
    def failure(url,limit):calls.append(url);return 200,'text/html',b'headers',b'partial',False
    with TemporaryDirectory() as folder,ExitStack() as stack,redirect_stdout(io.StringIO()):
        out,raw=Path(folder)/'work',Path(folder)/'raw'
        stack.enter_context(patch.object(C,'OUT',out));stack.enter_context(patch.object(C,'RAW',raw))
        stack.enter_context(patch.object(G,'authorize',lambda _:permit));stack.enter_context(patch.object(T,'fetch',failure))
        try:C.run()
        except ValueError:pass
        else:raise AssertionError('partial accepted')
        assert len(calls)==1 and (raw/'2014.body').read_bytes()==b'partial' and (out/'STOP.json').exists()
    print('PASS S11 stdlib fakeTLS9cases/caps64k+body/noextraByte/partial/redirect1GET/STOPraw; HTTP 0')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true',required=True)
    parser.parse_args();check()
