"""Independent numeric reading of registered 510 analysis/review only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'

def audit():
 text=(ROOT/'deep_510/ANALIZ.md').read_text();summary=pd.read_csv(ROOT/'deep_510/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_510/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_510/REZ.csv').set_index(['period','h','pravilo']);base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 def token(value,precision,target=text):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in target,(value,precision)
 for rule in ('P5','P22','P63'):
  better=[score.loc[(p,22,'H510_'+rule),'m17']<base.loc[(p,22,'H152_P22'),'m17'] for p in ('T2019','full_bez2022')];assert not all(better)
 t=summary.loc[('H510_P22','T2019',22)];f=summary.loc[('H510_P22','full',22)];g=groups.loc[groups.rule.eq('H510_P22')&groups.h.eq(22)]
 def group(period,axis,key):return g.loc[g.period.eq(period)&g.axis.eq(axis)&g.key.eq(key)].iloc[0]
 assert f.dq<0;token(abs(f.dq),6)
 for axis,key in [('shock','many'),('shock','rest'),('state','0'),('year','2022'),('year','2020')]:token(group('full',axis,key).dq,6)
 assert f.fixed==130 and f.new==77
 for axis,count in [('year',6),('month',75),('ticker',16)]:assert int(g.loc[g.period.eq('full')&g.axis.eq(axis),'dq'].lt(0).sum())==count
 assert score.loc[('full_bez2022',22,'H510_P22'),'m17']<base.loc[('full_bez2022',22,'H152_P22'),'m17'];assert f.dmse>0 and f.dmae>0
 token((f.rmse-f.rmse0)*1e4,4);token((f.mae-f.mae0)*1e4,4);token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2);token(f.dm0-f.dm,4)
 first=summary.loc[('H510_P22','full',1)];token((first.rmse-first.rmse0)*1e4,2)
 assert t.dq>0 and t.fixed==3 and t.new==16;token(t.dq,6)
 for axis,key in [('direction','down'),('month','2019-12'),('ticker','MTLR'),('ticker','PHOR'),('shock','few')]:token(group('T2019',axis,key).dq,6)
 for axis,count in [('ticker',4),('month',6)]:assert int(g.loc[g.period.eq('T2019')&g.axis.eq(axis),'dq'].lt(0).sum())==count
 assert t.dmae<0 and t.dmse>0;token((t.mae-t.mae0)*1e4,5);token((t.rmse-t.rmse0)*1e4,5)
 for h in (1,5):
  row=summary.loc[('H510_P22','T2019',h)];assert row.dmae<0 and row.dmse>0
 for h in (5,22):token(score.loc[('T2019',h,'H510_P5'),'m17'],6)
 review=pd.read_csv(ROOT/'review_510/SUMMARY.csv');prose=(ROOT/'review_510/RAZBOR.md').read_text()
 for h,p in review.groupby('h'):
  token(100*(p.within_tp/p.qlike).mean(),2,prose);token(p.within_ticker.min(),6,prose);token((p.qlike-p.single).min(),6,prose)
 h22=review.loc[review.h.eq(22)];token(h22.few.min(),5,prose);token(h22.few.max(),5,prose);assert h22.many_n.eq(6).all();token(100*h22.div_share.min(),2,prose);token(100*h22.div_share.max(),2,prose)
 print('PASS510analysis and REVIEW_140 prose arithmetic;no additional evaluations;external literature/strategy not audited',flush=True)
if __name__=='__main__':audit()
