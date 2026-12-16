"""Freeze a complete early source axis; collection and old public153 stay untouched."""
import datetime as dt,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent;W=R/'weekly';P=R/'public_early520'

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k.lower()!='set-cookie'}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def main():
 start=dt.date(2014,1,3)
 keys={(s,(start+dt.timedelta(days=7*k)).isoformat()) for k in range(260) for s in ('NFCI','ANFCI')}
 allrows=json.loads((W/'manifest.json').read_text());rows=[r for r in allrows if (r['series'],r['vintage_date']) in keys]
 got={(r['series'],r['vintage_date']) for r in rows}
 if got!=keys:raise SystemExit('PENDING: early axis requires '+str(len(keys-got))+' additional responses')
 assert len(rows)==520 and all(r['passed'] for r in rows)
 for r in rows:assert hashlib.sha256((W/'bodies'/r['file']).read_bytes()).hexdigest()==r['sha256']
 original=(json.dumps(rows,indent=2)+'\n').encode();raw=R/'frozen520_manifest.json'
 if raw.exists():assert raw.read_bytes()==original
 else:raw.write_bytes(original)
 public=(json.dumps(clean(rows),indent=2)+'\n').encode();P.mkdir(exist_ok=True)
 path=P/'manifest.json'
 if path.exists():assert path.read_bytes()==public
 else:path.write_bytes(public)
 linkage=dict(scope='EARLY_2014_2018_SOURCE_ONLY_NOT_MODEL',records=520,first_friday='2014-01-03',last_friday='2018-12-21',max_origin_date='2018-12-29',original_manifest='frozen520_manifest.json',original_sha256=hashlib.sha256(original).hexdigest(),public_manifest='public_early520/manifest.json',public_sha256=hashlib.sha256(public).hexdigest(),redaction='Only case-insensitive Set-Cookie keys removed',body_hashes_unchanged=True,source_model_admission=False)
 (P/'LINKAGE.json').write_text(json.dumps(linkage,indent=2)+'\n')
 (P/'FILES.txt').write_text('\n'.join([str(path),str(P/'LINKAGE.json')]+[str(W/'bodies'/r['file']) for r in rows])+'\n')
 print('PASS: immutable early520 raw/public linkage; independent admission still required')
if __name__=='__main__':main()
