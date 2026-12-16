"""Exactly three document requests; no CSV or network on import."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,urllib.request,urllib.error
ROOT=Path(__file__).resolve().parent
PLAN=[('VIXCLS_attempt2.html','https://alfred.stlouisfed.org/series?seid=VIXCLS')]
LIMIT=655360
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None

def main():
    if '--fetch' not in sys.argv:
        print('No network; explicit --fetch required');return
    if (ROOT/'manifest_vix_retry.json').exists():raise RuntimeError('No automatic replay of attempts')
    (ROOT/'bodies').mkdir(exist_ok=True);(ROOT/'local_headers').mkdir(exist_ok=True)
    first=json.loads((ROOT/'manifest.json').read_text())['records'][0]
    assert (datetime.now(timezone.utc)-datetime.fromisoformat(first['received_utc'])).total_seconds()>=60
    results=[]
    for name,url in PLAN:
        started=datetime.now(timezone.utc).isoformat();status=None;final=url;headers={};error=None
        try:
            with urllib.request.build_opener(NoRedirect()).open(url,timeout=30) as f:
                status,final,headers=f.status,f.url,dict(f.headers);body=f.read(LIMIT+1)
        except urllib.error.HTTPError as e:
            status,final,headers=e.code,e.url,dict(e.headers);body=e.read(LIMIT+1);error=type(e).__name__
        except Exception as e:
            body=b'';error=type(e).__name__
        received=datetime.now(timezone.utc).isoformat()
        (ROOT/'bodies'/name).write_bytes(body)
        raw=ROOT/'local_headers'/f'{name}.json';raw.write_text(json.dumps(headers,indent=2)+'\n')
        public={k:v for k,v in headers.items() if k.lower() not in ('set-cookie','set-cookie2')}
        ok=status==200 and final==url and len(body)<=LIMIT
        results.append(dict(body=f'bodies/{name}',requested_url=url,final_url=final,status=status,
            bytes=len(body),sha256=hashlib.sha256(body).hexdigest(),headers=public,
            content_type=headers.get('Content-Type'),started_utc=started,received_utc=received,
            raw_headers_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),error=error,transport_pass=ok,attempt_number=2,previous_failure_sha256=first['sha256']))
        record=dict(records=results,requests=len(results),total_document_attempts=4,prior_document_bytes=193813,bytes=sum(r['bytes'] for r in results),
            complete=len(results)==1,source_model_admission=False,predictor_admission=False)
        (ROOT/'manifest_vix_retry.json').write_text(json.dumps(record,indent=2)+'\n')
        print(name,status,len(body),ok,flush=True)
        if not ok:raise RuntimeError('STOP: request failure or redirect; no retry')
        assert record['bytes']+record['prior_document_bytes']<=2000000

if __name__=='__main__':main()
