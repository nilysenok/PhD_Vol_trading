"""Independent real HTTPResponse grammar over fake byte streams; zero HTTP."""
from io import BytesIO
from unittest.mock import patch
import http.client,ssl
from docs.plany.gibrid.source_s11_initial_plan import transport as T,guard as G

def check():
    url=G.universe()['documents'][0]['url'];state=dict(wire=b'',calls=[],closed=0,timeout=False)
    class Stream(BytesIO):
        def readinto(self,buffer):
            if state['timeout']:raise TimeoutError('invented body timeout')
            return super().readinto(buffer)
        def read(self,n=-1):
            if state['timeout']:raise TimeoutError('invented body timeout')
            return super().read(n)
    class Socket:
        def makefile(self,*args,**kwargs):return Stream(state['wire'])
    class Connection:
        def __init__(self,host,timeout,context):
            assert host=='www.federalreserve.gov' and timeout==60 and context.check_hostname and context.verify_mode==ssl.CERT_REQUIRED
        def request(self,method,path,headers):
            assert method=='GET' and path.startswith('/newsevents/pressreleases/') and not({k.lower() for k in headers}&{'authorization','cookie','proxy-authorization'});state['calls'].append(path)
        def getresponse(self):
            self.response=self.response_class(Socket(),method='GET');self.response.begin();return self.response
        def close(self):state['closed']+=1
    def scenario(wire,limit=16,timeout=False):
        state.update(wire=wire,calls=[],closed=0,timeout=timeout)
        with patch.object(http.client,'HTTPSConnection',Connection):result=T.fetch(url,limit)
        assert len(state['calls'])==1 and state['closed']==1 and len(result[2])<=64000 and len(result[3])<=limit
        return result
    prefix=b'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n'
    assert scenario(prefix+b'Content-Length: 3\r\n\r\nabc')[3:]==(b'abc',True)
    assert scenario(prefix+b'Content-Length: 3\r\n\r\n')[3:]==(b'',False)
    assert scenario(prefix+b'Content-Length: 3\r\n\r\nab')[3:]==(b'ab',False)
    assert scenario(prefix+b'Content-Length: 17\r\n\r\nignored oversizebody')[3:]==(b'',False)
    assert scenario(prefix+b'\r\nabc')[3:]==(b'abc',True)
    assert scenario(prefix+b'\r\n1234567890123456')[3:]==(b'1234567890123456',False)
    assert scenario(prefix+b'Transfer-Encoding: chunked\r\n\r\n5\r\nabc')[3:]==(b'abc',False)
    response=scenario(prefix+b'Content-Length: 3\r\n\r\nabc',timeout=True);assert response[2].startswith(prefix) and not response[4],(response[0],response[2],response[4])
    response=scenario(prefix+b'X-Large: '+b'x'*100000+b'\r\n\r\n');assert len(response[2])==64000 and not response[4]
    response=scenario(b'HTTP/1.1 302 Found\r\nLocation: https://unrequested.invalid/\r\nContent-Length: 0\r\n\r\n');assert response[0]==302
    with patch.object(http.client,'HTTPSConnection',side_effect=AssertionError('connection for forbidden URL')):
        for forbidden in ('http://www.federalreserve.gov/x','https://unrequested.invalid/x',url+'?extra=1'):
            try:T.fetch(forbidden,16)
            except ValueError:pass
            else:raise AssertionError('unrequested URL accepted')
    return dict(passed=True,fake_wire_cases=10,forbidden_URLs=3,early_header_cap64000=True,body_cap_no_extra_probe=True,known_CL_strict=True,partial_and_timeout_preserved=True,one_GET_no_redirect_retry=True,TLS_default_verified=True,actual_HTTP=0)
if __name__=='__main__':print(check())
