"""Build publication-safe metadata copies; originals and collector stay untouched."""
import hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
P=R/'public'
# No live weekly manifest is published before its full independent audit.
STATIC=[p for p in R.glob('*.json') if p.name not in ('COLLECTION_CHECKPOINT.json','TRANSPORT_NOTE.json')]

def clean(x):
 if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k.lower()!='set-cookie'}
 if isinstance(x,list):return [clean(v) for v in x]
 return x

def count(x):
 if isinstance(x,dict):return sum(1 for k in x if k.lower()=='set-cookie')+sum(count(v) for k,v in x.items() if k.lower()!='set-cookie')
 if isinstance(x,list):return sum(count(v) for v in x)
 return 0

def main():
 P.mkdir(exist_ok=True);links=[]
 for path in sorted(STATIC):
  original=path.read_bytes();data=json.loads(original);safe=clean(data)
  # Keep byte-identical copies when no cookie fields exist.
  public=original if count(data)==0 else (json.dumps(safe,indent=2)+'\n').encode()
  out=P/path.name
  if out.exists():assert out.read_bytes()==public,('Immutable published copy changed',path.name)
  else:out.write_bytes(public)
  assert json.loads(public)==clean(data) and count(json.loads(public))==0
  links.append(dict(original_path=str(path.relative_to(R)),public_path=str(out.relative_to(R)),original_sha256=hashlib.sha256(original).hexdigest(),public_sha256=hashlib.sha256(public).hexdigest(),removed_set_cookie_fields=count(data),other_parsed_fields_unchanged=True))
 # Inspect ALL original JSON files, including current live collector metadata,
 # without modifying or publishing the growing collector manifest.
 audit=[]
 for path in sorted(R.rglob('*.json')):
  if P in path.parents:continue
  body=path.read_bytes();x=json.loads(body)
  audit.append(dict(path=str(path.relative_to(R)),original_sha256=hashlib.sha256(body).hexdigest(),set_cookie_fields=count(x)))
 (P/'LINKAGE.json').write_text(json.dumps(dict(policy='Remove only case-insensitive Set-Cookie dictionary keys; no CSV or parsed source fields changed',links=links,live_manifest_not_published=True),indent=2)+'\n')
 (P/'ORIGINAL_JSON_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
 print('PASS:',len(links),'static metadata copies;',sum(r['removed_set_cookie_fields'] for r in links),'opaque cookie fields omitted; originals untouched')
if __name__=='__main__':main()
