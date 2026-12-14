"""Check only card-specified review410 claims against existing SUMMARY/DEEP."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def audit():
 p=pd.read_csv(ROOT/'review_410/SUMMARY.csv');rows=[]
 for h,share,floor in [(1,78.69,.222890),(5,69.36,.315063),(22,64.47,.367015)]:
  q=p[p.h.eq(h)];actual=float((q.within_tp/q.qlike*100).mean());small=float(q.within_ticker.min())
  assert abs(actual-share)<.005 and abs(small-floor)<.0000005;rows.append(dict(h=h,within_date_share=actual,minimum_paper_scale=small))
 remain=float((p.loc[p.h.eq(22),'qlike']-p.loc[p.h.eq(22),'single']).min());assert abs(remain-.334645)<.0000005
 d=pd.read_csv(ROOT/'deep_408/SUMMARY.csv');d=d.loc[d.rule.eq('H408_P22')&d.period.eq('T2019')].set_index('h');assert d.loc[1,'dq']<0 and d.loc[22,'dq']>0
 pd.DataFrame(rows).to_csv(ROOT/'proverka/REVIEW410_TEXT_NUMBERS.csv',index=False)
 print('PASS already-published review410 claims',rows,'without_single',remain,'408P22 improvesh1/worsensh22 versus H152_P22')
 print('No extra decompositions; bibliography not assessed')
if __name__=='__main__':audit()
