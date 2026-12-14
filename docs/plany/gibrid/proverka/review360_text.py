"""Check already published numeric claims in review360, no forecasts added."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_360/SUMMARY.csv');sv=pd.read_csv(ROOT/'SVOD_150_359.csv');text=(ROOT/'review_360/RAZBOR.md').read_text();rows=[]
 expected={1:(78.35,.221362),5:(70.28,.310260),22:(66.02,.359358)}
 for h,(share,floor) in expected.items():
  q=p[p.h.eq(h)];actual=float((q.within_tp/q.qlike*100).mean());small=float(q.within_ticker.min())
  assert abs(actual-share)<.005 and abs(small-floor)<.0000005
  assert q.qlike.nunique()==1
  rows.append(dict(h=h,within_date_share=actual,minimum_paper_scale=small))
 remain=float((p.loc[p.h.eq(22),'qlike']-p.loc[p.h.eq(22),'single']).iloc[0]);assert abs(remain-.327405)<.0000005
 totals=dict(formulas=len(sv),level0=int(sv.level0.sum()),level1=int(sv.level1.sum()),level2=int(sv.level2.sum()),full_goals=int(sv.goals_full.eq(3).sum()),any_test_goals=int(sv.goals_test.gt(0).sum()),improve_full=int(sv.improve_full.sum()),improve_test=int(sv.improve_test.sum()),improve_all=int(sv.improve_all.sum()))
 assert totals==dict(formulas=630,level0=453,level1=630,level2=0,full_goals=613,any_test_goals=0,improve_full=24,improve_test=15,improve_all=0)
 import csv
 with (ROOT/'SVOD_150_359.csv').open() as f:
  source=list(csv.DictReader(f));keys=['full_h1','full_h5','full_h22','T2019_h1','T2019_h5','T2019_h22'];assert len(set(tuple(row[k] for k in keys) for row in source))==630
 reg=pd.read_csv(ROOT/'OTKRYTIYA.csv');last=reg.loc[reg.krug.eq(359)].iloc[-1];assert last.nakop_pary_full==1406 and last.nakop_pary_T2019==1345
 pd.DataFrame(rows).to_csv(ROOT/'proverka/REVIEW_360_TEXT_NUMBERS.csv',index=False)
 print(rows,'remaining without single',remain,totals)
 print('PASS text numeric claims; all630 textual six-tuples unique; registry1406/1345; bibliography not assessed')
 print('RAZBOR SHA256',hashlib.sha256(text.encode()).hexdigest())
if __name__=='__main__':audit()
