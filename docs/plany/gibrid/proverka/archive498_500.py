"""Verify registered preservation of pre-correction499/500 files, no scores."""
from pathlib import Path
import hashlib,json
REPO=Path(__file__).resolve().parents[4]
def audit(n):
 manifest=REPO/f'docs/plany/gibrid/initial{n}/SHA256.txt';count=0
 for line in manifest.read_text().splitlines():
  digest,name=line.split(None,1);p=(REPO/name.strip()).resolve();assert p.is_relative_to(REPO) and f'initial{n}' in p.parts
  sha=hashlib.sha256()
  with p.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):sha.update(block)
  assert sha.hexdigest()==digest,(n,name);count+=1
 print(json.dumps(dict(round=n,status='PASS',preserved_files=count,new_forecasts=0,metric_reads=0)),flush=True)
if __name__=='__main__':
 for n in (499,500):audit(n)
