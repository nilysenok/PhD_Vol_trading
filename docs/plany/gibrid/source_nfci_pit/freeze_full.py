"""Publication-safe full collection snapshot; does not extend model admission."""
import datetime as dt,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'weekly';P=R/'public_full626'
def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k.lower()!='set-cookie'}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def main():
 status=json.loads((W/'STATUS.json').read_text());assert status['collection_passed'] and status['responses']==626
 rows=json.loads((W/'manifest.json').read_text())
 keys={(s,(dt.date(2014,1,3)+dt.timedelta(days=7*k)).isoformat()) for k in range(313) for s in ('NFCI','ANFCI')}
 assert len(rows)==626 and {(r['series'],r['vintage_date']) for r in rows}==keys
 assert all(r['passed'] for r in rows)
 for r in rows:assert hashlib.sha256((W/'bodies'/r['file']).read_bytes()).hexdigest()==r['sha256']
 original=(json.dumps(rows,indent=2)+'\n').encode();raw=R/'frozen626_manifest.json'
 if raw.exists():assert raw.read_bytes()==original
 else:raw.write_bytes(original)
 public=(json.dumps(clean(rows),indent=2)+'\n').encode();P.mkdir(exist_ok=True)
 path=P/'manifest.json'
 if path.exists():assert path.read_bytes()==public
 else:path.write_bytes(public)
 info=dict(scope='FULL_2014_2019_SOURCE_COLLECTION_ONLY',records=626,first_friday='2014-01-03',last_friday='2019-12-27',original_sha256=hashlib.sha256(original).hexdigest(),public_sha256=hashlib.sha256(public).hexdigest(),redaction='Only case-insensitive Set-Cookie keys removed',body_hashes_unchanged=True,source_model_admission=False,early2014_2018_admission_unchanged=True,successful_retries=sum(r.get('attempt_number',1)>1 for r in rows))
 (P/'LINKAGE.json').write_text(json.dumps(info,indent=2)+'\n')
 failure_paths=[]
 failure_public=P/'failures';failure_public.mkdir(exist_ok=True)
 for src in sorted((W/'failures').glob('*_attempt*.json')):
  dst=failure_public/src.name
  dst.write_text(json.dumps(clean(json.loads(src.read_text())),indent=2)+'\n');failure_paths.append(str(dst))
 for html in sorted((W/'failures').glob('*_attempt1.html')):
  dst=failure_public/html.name;dst.write_bytes(html.read_bytes());failure_paths.append(str(dst))
 (R/'FILES_PUBLIC626.txt').write_text('\n'.join([str(path),str(P/'LINKAGE.json'),str(R/'freeze_full.py')]+failure_paths+[str(W/'bodies'/r['file']) for r in rows])+'\n')
 print('PASS: full626 immutable public metadata; no model-scope extension')
if __name__=='__main__':main()
