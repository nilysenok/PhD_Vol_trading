"""Text/link check against already audited aggregates; no metric calculation."""
from pathlib import Path
import hashlib,re
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def check():
 p=ROOT/'review_500/arch/REVIZIYA.md';text=p.read_text();print('REVIZIYA SHA256',hashlib.sha256(p.read_bytes()).hexdigest())
 links=re.findall(r'\[([^]]+)\]\(([^)]+)\)',text)
 for label,link in links:
  q=(p.parent/link).resolve();assert q.is_file(),(label,link);print('PASS LINK',label,link,hashlib.sha256(q.read_bytes()).hexdigest())
 g=pd.read_csv(ROOT/'proverka/REVIEW500_GROUPS_INDEPENDENT.csv',float_precision='round_trip');total=g.loc[g['first'].eq(150)&g['last'].eq(500)].iloc[0]
 for key,token in [('count','1 053'),('unique','1 046'),('full3','1 013')]:assert int(total[key])==int(token.replace(' ','')) and token in text
 for key in ('t1','t5','t22','six','dm3'):assert total[key]==0
 for line,keys in [('QLIKE           34         20           3',['m17_full','m17_T2019','m17_six']),('RMSE           112         45          21',['rmse_full','rmse_T2019','rmse_six']),('MAE            201        172          69',['mae_full','mae_T2019','mae_six'])]:
  assert line in text
  assert [int(total[k]) for k in keys]==[int(x) for x in re.findall(r'\d+',line)]
 r=pd.read_csv(ROOT/'proverka/REVIEW500_RANGES_INDEPENDENT.csv',float_precision='round_trip')
 for row in r.loc[r.metric.str.startswith(('full_','T2019_'))&~r.metric.str.startswith('full_bez')].itertuples():
  for v in (row.min,row.median,row.max):assert f'{v:.6f}'.replace('.',',') in text,(row.metric,v)
 for row in r.loc[r.metric.eq('ratio')].itertuples():
  for v in (row.min,row.median,row.max):assert f'{v:.6f}'.replace('.',',') in text
 j=pd.read_csv(ROOT/'proverka/REVIEW500_JOINT_CONTRACT_INDEPENDENT.csv',float_precision='round_trip').set_index('n').loc[0]
 for c in ('c12','c13','c23'):assert f'{j[c]:.3f}'.replace('.',',') in text
 assert f'{j.oracle:.6f}'.replace('.',',') in text
 inv=pd.read_csv(ROOT/'review_500/arch/inventory.csv');assert inv.loc[inv.n.eq(29),'report'].iloc[0]=='krug_29/OTCHET.md'
 assert (ROOT/'krug_29/OTCHET.md').is_file()
 print('PASS published text numbers, links and report29; no forecasts or metric calculations')
if __name__=='__main__':check()
