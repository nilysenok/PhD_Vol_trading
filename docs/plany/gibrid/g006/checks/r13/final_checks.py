"""Integrity, repeated-2015 and published prose checks; no new model."""
from pathlib import Path
import hashlib,re
import pandas as pd
HERE=Path(__file__).parent;OWN=HERE/'calc0';OTHER=HERE.parents[1]/'reserve/r13/out'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
for base,filename,col in [(OWN,'frozen.csv','path'),(OWN,'manifest.csv','path'),(OTHER,'frozen.csv','file')]:
 q=pd.read_csv(base/filename)
 for r in q.to_dict('records'):
  path=base/r[col];assert path.parent==base and path.suffix=='.csv'
  expect=r.get('sha256',r.get('sha'));assert sha(path)==expect,(path,'changed after freeze')
 checks.append(dict(check=str(base.name)+'/'+filename,n=len(q),status='PASS'))
for file in ('R13_EARLY_LEDGER.csv','dates.csv','support.csv','params.csv'):
 q=pd.read_csv(OWN/file,dtype=str,keep_default_na=False)
 a=q[q.branch.eq('E2016')&q.block.str.startswith('2015')].drop(columns='branch').reset_index(drop=True)
 b=q[q.branch.eq('E2018')&q.block.str.startswith('2015')].drop(columns='branch').reset_index(drop=True)
 assert a.equals(b),file
 checks.append(dict(check='2015 exact '+file,n=len(a),status='PASS'))
ledger=pd.read_csv(OWN/'R13_EARLY_LEDGER.csv',float_precision='round_trip',keep_default_na=False)
assert len(ledger)==544 and ledger.attempts.sum()==180 and ledger.full_openings.sum()==0 and ledger.test2019_openings.sum()==0
assert dict(ledger.kind.value_counts())==dict(loss=180,name=238,contrast=126)
checks.append(dict(check='ledger counts and openings',n=544,status='PASS'))
text=(OTHER.parent/'README.md').read_text();ct=ledger[ledger.kind.eq('contrast')&ledger.block.isin(['2016','2018'])].set_index(['block','rule'])
count=0
for line in text.splitlines():
 cells=[v.strip() for v in line.strip().strip('|').split('|')]
 if len(cells)==5 and cells[0] in ('A/U','A/TA','B/A','B/TB','C/B','C/TC','C/A'):
  expected=[ct.loc[(year,cells[0]),field] for year in ('2016','2018') for field in ('m17','J')]
  for v,w in zip(cells[1:],expected):assert abs(float(v.replace('−','-').replace(',','.'))-float(w))<=.5e-6
  count+=4
assert count==28
assert 'само по\nсебе не проверяет случайность и причинность' in text
checks.append(dict(check='README table and scientific limit',n=28,status='PASS'))
pd.DataFrame(checks).to_csv(HERE/'final_integrity.csv',index=False)
pd.DataFrame([dict(file=p.name,sha256=sha(p)) for p in sorted(HERE.glob('*.py'))]).to_csv(HERE/'checker_SHA.csv',index=False)
print('PASS',sum(r['n'] for r in checks),'integrity/repeated/text checks')
