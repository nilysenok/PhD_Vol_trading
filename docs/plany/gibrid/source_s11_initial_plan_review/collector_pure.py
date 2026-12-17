"""Independent six-document safe export and failed-attempt preservation tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import ExitStack,redirect_stdout
from io import StringIO
import json
from .parser_pure import invented
from docs.plany.gibrid.source_s11_initial_plan import collector as C,guard as G,transport as T,parser as P

def check():
    docs=G.universe()['documents'];permit=dict(scope=G.SCOPE,documents=docs,auth_sha256='INVENTED');calls=[]
    headers=b'HTTP/1.1 200 OK\r\nSet-Cookie: MOCK_PRIVATE_COOKIE_X\r\nContent-Type: text/html\r\n\r\n'
    def fetch(url,limit):
        assert limit==1000000;calls.append(url);r=next(r for r in docs if r['url']==url)
        return 200,'text/html',headers,invented(r)[0],True
    with TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(StringIO()):
        out,raw=Path(tmp)/'work',Path(tmp)/'raw';stack.enter_context(patch.object(C,'OUT',out));stack.enter_context(patch.object(C,'RAW',raw));stack.enter_context(patch.object(G,'authorize',return_value=permit));stack.enter_context(patch.object(T,'fetch',fetch))
        C.run();manifest=json.loads((out/'manifest.json').read_text());assert len(calls)==manifest['GET_attempts']==6
        assert manifest['collection_complete'] is True and manifest['source_admitted'] is False and manifest['model_features'] is False and manifest['price_RV_Y_reads']==manifest['fit']==manifest['metrics']==0
        assert all('MOCK_PRIVATE_COOKIE_X' not in p.read_text() for p in out.glob('*.json')) and len(list(raw.iterdir()))==12
        try:C.run()
        except ValueError:pass
        else:raise AssertionError('attempt overwritten')
        assert len(calls)==6
    negative=0
    for status,kind,complete in [(302,'text/html',True),(200,'text/html',False),(200,'application/json',True)]:
        with TemporaryDirectory() as tmp,ExitStack() as stack,redirect_stdout(StringIO()):
            out,raw=Path(tmp)/'work',Path(tmp)/'raw';attempt=[]
            def failed(url,limit):attempt.append(url);return status,kind,headers,b'partial',complete
            stack.enter_context(patch.object(C,'OUT',out));stack.enter_context(patch.object(C,'RAW',raw));stack.enter_context(patch.object(G,'authorize',return_value=permit));stack.enter_context(patch.object(T,'fetch',failed));stack.enter_context(patch.object(P,'parse',side_effect=AssertionError('parser before transport metadata')))
            try:C.run()
            except ValueError:negative+=1
            else:raise AssertionError('bad transport outcome accepted')
            assert len(attempt)==1 and (out/'RUN_INTENT.json').exists() and (out/'REQUEST_1.json').exists() and (out/'STOP.json').exists() and (raw/'2014.body').read_bytes()==b'partial' and not(out/'manifest.json').exists()
    return dict(passed=True,six_GET_mock=True,no_public_cookie_headers=True,failed_metadata_cases=negative,attempt_and_partial_preserved=True,no_overwrite_retry=True,source_admission=False,actual_HTTP=0)
if __name__=='__main__':print(check())
