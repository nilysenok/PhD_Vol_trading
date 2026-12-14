"""Check existing profile presentation and preserved output hashes only."""
from pathlib import Path
import pandas as pd
import re,json,hashlib
ROOT=Path(__file__).resolve().parent

def check():
 p=pd.read_csv(ROOT/'PROFILE.csv',float_precision='round_trip').set_index(['block','ticker','field']);text=(ROOT/'ANALYSIS.md').read_text();rows=re.findall(r'^([A-Z]+)\s+([0-9.e+-]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$',text,re.M);assert len(rows)==17
 for ticker,rv,phi,beta,hhi in rows:
  assert float(rv)==float(f'{p.loc[("D",ticker,"rv_median"),"estimate"]:.3e}')
  for token,field,digits in [(phi,'ar1_phi',3),(beta,'market_logrv_beta',3),(hhi,'turnover_hhi_median',4)]:assert token==f'{p.loc[("D",ticker,field),"estimate"]:.{digits}f}'
 for q in ROOT.rglob('*.md'):
  for label,link in re.findall(r'\[([^]]+)\]\(([^)]+)\)',q.read_text()):
   if not link.startswith(('http:','https:')):assert (q.parent/link).resolve().is_file(),(q,link)
  if q.name=='ANALYSIS.md' or q.parent.name=='profiles':
   for block in q.read_text().split('```')[1::2]:assert all(len(line)<=60 for line in block.splitlines()),q
 v=json.loads((ROOT/'VERIFICATION.json').read_text())
 for name,expected in v['primary_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
 print('PASS all17 narrative-table rows, local links, widths and eight preserved hashes')
if __name__=='__main__':check()
