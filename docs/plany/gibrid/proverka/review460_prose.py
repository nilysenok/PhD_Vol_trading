"""Registered review460 arithmetic only, no new cut or score."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_460/SUMMARY.csv')
 for h,share,level,single in [(1,78.10,.222974,.186164),(5,69.98,.314312,.262994),(22,65.39,.364976,.344320)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  print('PASS registered prose arithmetic',h)
 g=p.loc[p.h.eq(22)];assert round(float((g.qlike-g.single).min())-.310,6)==.034320
 summary=pd.read_csv(ROOT/'deep_457/SUMMARY.csv');group=pd.read_csv(ROOT/'deep_457/GROUPS.csv')
 overall=summary.loc[summary.rule.eq('H457_P22')&summary.period.eq('T2019')&summary.h.eq(22)];december=group.loc[group.rule.eq('H457_P22')&group.period.eq('T2019')&group.h.eq(22)&group.axis.eq('month')&group.key.eq('2019-12')]
 assert len(overall)==len(december)==1 and december.dq.iloc[0]<overall.dq.iloc[0]<0
 print('PASS published457P22 overall gain smaller than registered December contribution')
 print('No453 rerun or external literature/calendar validation; no new forecast/cut/score')
if __name__=='__main__':audit()
