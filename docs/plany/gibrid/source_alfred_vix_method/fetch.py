"""Exactly three document requests; no CSV or network on import."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,sys,urllib.request,urllib.error
ROOT=Path(__file__).resolve().parent
PLAN=[('VIXCLS.html','https://alfred.stlouisfed.org/series?seid=VIXCLS'),
      ('VXVCLS.html','https://alfred.stlouisfed.org/series?seid=VXVCLS'),
      ('IC14-075.pdf','https://cdn.cboe.com/resources/regulation/circulars/general/IC-CBOE-2014-075.pdf')]
LIMIT=655360
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        return None

def main():
    if '--fetch' not in sys.argv:
        print('No network; explicit --fetch required');return
    if (ROOT/'manifest.json').exists():raise RuntimeError('No automatic replay of attempts')
    (ROOT/'bodies').mkdir(exist_ok=True);(ROOT/'local_headers').mkdir(exist_ok=True)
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
            raw_headers_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),error=error,transport_pass=ok))
        record=dict(records=results,requests=len(results),bytes=sum(r['bytes'] for r in results),
            complete=len(results)==3,source_model_admission=False,predictor_admission=False)
        (ROOT/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
        print(name,status,len(body),ok,flush=True)
        if not ok:raise RuntimeError('STOP: request failure or redirect; no retry')
        assert record['bytes']<=2000000

if __name__=='__main__':main()
