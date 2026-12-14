"""Registered review470 arithmetic only, no source inventory recalculation."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_470/SUMMARY.csv')
 for h,share,level,single in [(1,78.41,.225082,.183225),(5,69.49,.318494,.286065),(22,64.59,.369841,.336017)]:
  g=p.loc[p.h.eq(h)];assert len(g)==3
  assert round(float((g.within_tp/g.qlike).mean()*100),2)==share
  assert round(float(g.within_ticker.min()),6)==level
  assert round(float((g.qlike-g.single).min()),6)==single
  print('PASS registered prose arithmetic',h)
 g=p.loc[p.h.eq(22)];assert round(float((g.qlike-g.single).min())-.310,6)==.026017
 print('RVI source separately approved, not recalculated; external studies not checked; no new forecast/cut/score')
if __name__=='__main__':audit()
