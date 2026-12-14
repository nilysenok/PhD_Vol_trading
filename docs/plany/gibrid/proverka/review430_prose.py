"""Only arithmetic and comparisons already registered in review430."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_430/SUMMARY.csv')
 for h,share,level,single in [(1,78.36,.221343,.187573),(5,70.28,.310232,.283600),(22,66.02,.359379,.327428)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  print('PASS registered prose arithmetic',h)
 g=p.loc[p.h.eq(22)]
 assert round(float(g.within_ticker.min())-.310,6)==.049379
 assert round(float((g.qlike-g.single).min())-.310,6)==.017428
 for n,period,sign in [(424,'T2019',1),(424,'full',-1),(425,'full',1)]:
  contrast=pd.read_csv(ROOT/f'krug_{n}/CONTRAST.csv');v=contrast.loc[contrast.period.eq(period)&contrast.h.eq(22),'delta']
  assert len(v)==3 and (v*sign>0).all()
  print('PASS already-published network comparison',n,period)
 base=pd.read_csv(ROOT/'krug_152/REZ.csv');base=base.loc[base.period.eq('T2019')&base.pravilo.eq('H152_P22')].set_index('h').m17
 residual=pd.read_csv(ROOT/'krug_428/REZ.csv');residual=residual.loc[residual.period.eq('T2019')]
 assert len(residual)==9
 for row in residual.itertuples(index=False):assert row.m17>base.loc[row.h]
 print('PASS already-published 428 versus retained baseline, allT2019 rows')
 print('No forecasts, new metrics, diagnostic cuts or outside-calendar facts calculated')
if __name__=='__main__':audit()
