"""Independent arithmetic of already published review400, no forecast openings."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_400/SUMMARY.csv')
 for h,share,minimum in [(1,78.35,.221307),(5,70.27,.310219),(22,66.02,.359361)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==minimum
  print('PASS prose shares and ideal paper multiplier residual',h)
 q=p.loc[p.h.eq(22)]
 assert round(float(q.within_ticker.min())-.310,6)==.049361
 assert round(float((q.qlike-q.single).min()),6)==.327408
 assert round(float((q.qlike-q.single).min())-.310,6)==.017408
 text=pd.read_csv(ROOT/'proverka/TEXT_PLAN_AUDIT.csv',keep_default_na=False)
 assert len(text)==1171 and text.record_date.ne('').sum()==1168
 cover=pd.read_csv(ROOT/'krug_400/COVER.csv');g=cover.loc[cover.period.eq('T2019')&cover.h.eq(22)];assert len(g)==1
 assert g.x2.iloc[0]==8 #Wording refers to the same-day channel, not the three-day union.
 print('PASS archive counts and recorded channel incidence; no new forecasts, literature not rechecked')
if __name__=='__main__':audit()
