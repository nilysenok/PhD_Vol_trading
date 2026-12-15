from pathlib import Path
import hashlib
root=Path('../early_612')
manifest=Path('../early_612_replay/reconstruction.txt').read_text().splitlines()
sha={v:k for k,v in (s.split() for s in manifest[2:])}
files={f.name for f in root.glob('*.csv')}-{'decision.csv'}
assert {v for v in sha if v.endswith('.csv')}==files and len(files)==9
for key in sorted(files):
 calc=hashlib.sha256((root/key).read_bytes()).hexdigest()
 print(key,calc);assert sha[key]==calc
for name in ['FEATURES612_0.txt','COMPARE612_0.txt']:
 s=Path(name).read_text().splitlines()
 row,=[r for r in s if r.startswith('exit 0 length')]
 n,h=row.split()[3::2]
 print(name,n,h)
 assert sha[n]==h and any('sha' in r.lower() and 'PASS' in r for r in s)
assert len(sha)==11
print('9 CSV and 2 streams PASS. Recovery hashes only, no evidence of exact original in-memory tensors.')
