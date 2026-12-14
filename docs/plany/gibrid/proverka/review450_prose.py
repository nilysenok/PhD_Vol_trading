"""Arithmetic of registered review450 only; no new forecast or diagnostic cut."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_450/SUMMARY.csv')
 for h,share,level,single in [(1,78.32,.221480,.187617),(5,70.25,.310414,.283674),(22,65.87,.359851,.329585)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  print('PASS registered prose arithmetic',h)
 g=p.loc[p.h.eq(22)];assert round(float((g.qlike-g.single).min())-.310,6)==.019585
 base=pd.read_csv(ROOT/'krug_152/REZ.csv');base=base.loc[base.period.eq('T2019')&base.h.eq(22)&base.pravilo.eq('H152_P22')].m17.iloc[0]
 current=pd.read_csv(ROOT/'krug_450/REZ.csv');current=current.loc[current.period.eq('T2019')&current.h.eq(22)&current.pravilo.eq('H450_P22')].m17.iloc[0]
 assert round(float(current-base),6)==.000925
 phase=[]
 for n in (447,448,449):
  q=pd.read_csv(ROOT/f'krug_{n}/REZ.csv');phase.extend(q.loc[q.period.eq('T2019')&q.h.eq(22),'m17'])
 assert len(phase)==9 and sum(phase)/9>base
 print('PASS registered loss comparisons450/447–449 against retained baseline')
 print('No sector data or external literature checked; no new metrics or cuts')
if __name__=='__main__':audit()
