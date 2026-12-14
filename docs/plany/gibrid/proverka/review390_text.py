"""Verify numeric claims already published in card-specified review390/SVOD."""
from pathlib import Path
import csv
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_390/SUMMARY.csv');sv=pd.read_csv(ROOT/'SVOD_150_389.csv');rows=[]
 for h,share,floor in [(1,78.25,.221483),(5,70.30,.310029),(22,66.03,.359709)]:
  q=p[p.h.eq(h)];actual=float((q.within_tp/q.qlike*100).mean());small=float(q.within_ticker.min())
  assert abs(actual-share)<.005 and abs(small-floor)<.0000005
  rows.append(dict(h=h,within_date_share=actual,minimum_paper_scale=small))
 remain=float((p.loc[p.h.eq(22),'qlike']-p.loc[p.h.eq(22),'single']).min());assert abs(remain-.327780)<.0000005
 assert len(sv)==720 and sv.level0.sum()==516 and sv.level1.sum()==720 and sv.level2.sum()==0 and sv.goals_full.eq(3).sum()==698 and sv.goals_test.gt(0).sum()==0
 with (ROOT/'SVOD_150_389.csv').open() as f:
  source=list(csv.DictReader(f));keys=['full_h1','full_h5','full_h22','T2019_h1','T2019_h5','T2019_h22'];assert len(set(tuple(row[k] for k in keys) for row in source))==713
 improved=sv.loc[sv.improve_all];assert len(improved)==3 and improved['round'].eq(370).all()
 gains=-improved.delta_T2019_h22;assert abs(gains.min()-.000001116)<.0000000005 and abs(gains.max()-.000001664)<.0000000005
 gap=(sv.T2019_h22-sv.delta_T2019_h22-.310);assert np.max(abs(gap-.081451))<.0000005
 groups=pd.read_csv(ROOT/'deep_370/GROUPS.csv');g=groups.loc[groups.rule.eq('H370_P22')&groups.period.eq('T2019')&groups.h.eq(22)]
 assert int((g.loc[g.axis.eq('month'),'dq']<0).sum())==4 and int((g.loc[g.axis.eq('ticker'),'dq']<0).sum())==6
 pd.DataFrame(rows).to_csv(ROOT/'proverka/REVIEW390_TEXT_NUMBERS.csv',index=False)
 print('PASS already-published review/SVOD claims',rows,'without_single',remain,'SVOD720/713,516/720/0,698/0,improve_all3at370; h22month4/ticker6')
 print('Bibliography not certified; no new model/loss decomposition')
if __name__=='__main__':audit()
