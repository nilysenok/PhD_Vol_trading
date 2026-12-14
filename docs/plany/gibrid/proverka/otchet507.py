"""Independent arithmetic of registered 507 analysis, no additional evaluation."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'

def audit():
 text=(ROOT/'deep_507/ANALIZ.md').read_text();summary=pd.read_csv(ROOT/'deep_507/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_507/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_507/REZ.csv').set_index(['period','h','pravilo']);base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 def token(value,precision):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)
 for rule in ('P5','P22','P63'):
  better=[score.loc[(p,22,'H507_'+rule),'m17']<base.loc[(p,22,'H152_P22'),'m17'] for p in ('T2019','full_bez2022')];assert not all(better)
 token(score.loc[('full_bez2022',22,'H507_P5'),'m17'],6);assert score.loc[('full_bez2022',22,'H507_P5'),'m17']<base.loc[('full_bez2022',22,'H152_P22'),'m17']
 t1=summary.loc[('H507_P22','T2019',1)];t=summary.loc[('H507_P22','T2019',22)];f=summary.loc[('H507_P22','full',22)]
 assert t1.dq<0 and t1.dmae<0 and t1.dmse>0;token(abs(t1.dq),6);token(abs(t1.mae-t1.mae0)*1e4,4);token((t1.rmse-t1.rmse0)*1e4,5);assert t1.fixed==4 and t1.new==0 and summary.loc[('H507_P22','T2019',5),'new']==5
 assert t.dq>0 and t.dmae<0 and t.dmse>0;token(t.dq,6);token(abs(t.mae-t.mae0)*1e4,5);token((t.rmse-t.rmse0)*1e4,5);assert t.fixed==2 and t.new==14
 p=groups.loc[groups.rule.eq('H507_P22')&groups.h.eq(22)]
 def group(period,axis,key):return p.loc[p.period.eq(period)&p.axis.eq(axis)&p.key.eq(key)].iloc[0]
 for axis,key in [('direction','down'),('shock','rest'),('shock','few'),('state','0'),('month','2019-12'),('month','2019-11'),('ticker','MTLR'),('ticker','PHOR')]:token(group('T2019',axis,key).dq,6)
 for axis,count in [('month',6),('ticker',5)]:assert int(p.loc[p.period.eq('T2019')&p.axis.eq(axis),'dq'].lt(0).sum())==count
 for axis,count in [('month',74),('year',6),('ticker',15)]:assert int(p.loc[p.period.eq('full')&p.axis.eq(axis),'dq'].lt(0).sum())==count
 for axis,key in [('year','2022'),('year','2020'),('shock','many'),('state','0')]:token(group('full',axis,key).dq,6)
 assert f.dq<0 and abs(group('full','year','2022').dq)>abs(f.dq);token(abs(f.dq),6);assert f.fixed==92 and f.new==81;token((f.rmse-f.rmse0)*1e4,5);token((f.mae-f.mae0)*1e4,5);token(100*(f['mean']/f.mean0-1),2);token(100*(f.lrv/f.lrv0-1),2);token(f.dm0-f.dm,5)
 fifth=summary.loc[('H507_P22','full',5)];assert fifth.dq<0 and fifth.dmse>0 and fifth.dmae>0;token(abs(fifth.dq),6);first=summary.loc[('H507_P22','full',1)];assert first.dq>0 and first.dmse>0 and first.dmae>0
 print('PASS507analysis:allhypothesis criteria,QLIKE/RMSE/MAE/tails/directions/months/years/papers/states/NW/DM arithmetic;no additional evaluations',flush=True)
if __name__=='__main__':audit()
