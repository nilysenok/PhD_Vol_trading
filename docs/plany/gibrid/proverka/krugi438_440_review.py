"""Only arithmetic already printed in registered review440, no new diagnostics."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_440/SUMMARY.csv')
 for h,share,level,single in [(1,78.44,.221179,.186984),(5,69.48,.312288,.286023),(22,65.82,.360025,.328167)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  print('PASS registered prose arithmetic',h)
 assert round(float((g.qlike-g.single).min())-.310,6)==.018167
 joint=pd.read_csv(ROOT/'deep_440/JOINT.csv');r=joint.loc[joint.period.eq('T2019')&joint.h.eq(22)&joint.k.eq(22)]
 assert len(r)==1 and round(float(r.oracle.iloc[0]),6)==.002259
 base=pd.read_csv(ROOT/'krug_152/REZ.csv');base=base.loc[base.period.eq('T2019')&base.pravilo.eq('H152_P22')].set_index('h').m17
 assert round(float(base.loc[22]-.310),6)==.081451
 for n in (438,440):
  summary=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');g=summary.loc[summary.period.eq('T2019')&summary.pravilo.eq(f'H{n}_P22')].set_index('h')
  if n==438:
   for h in (1,5,22):assert g.loc[h,'m17']==base.loc[h]
  else:assert g.loc[22,'m17']>base.loc[22]
 print('PASS P22 scope: 438 disabled; 440 h22 worse; oracle and gap existing values')
 print('No forecasts, extra cuts, new metrics, or new source facts calculated')
if __name__=='__main__':audit()
