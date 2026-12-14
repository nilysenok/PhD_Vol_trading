"""Independent K507 interpretation of registered tables only; no new forecasts."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'

def audit():
 text=(ROOT/'deep_504/ANALIZ.md').read_text();summary=pd.read_csv(ROOT/'deep_504/SUMMARY.csv').set_index(['rule','period','h']);groups=pd.read_csv(ROOT/'deep_504/GROUPS.csv',dtype={'key':str});channels=pd.read_csv(ROOT/'deep_504/CHANNELS.csv').set_index(['h','channel'])
 scores=pd.read_csv(ROOT/'krug_504/REZ.csv').set_index(['period','h','pravilo']);base=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])
 for rule in ('P5','P22','P63'):
  for period in ('T2019','full_bez2022'):assert scores.loc[(period,22,'H504_'+rule),'m17']>base.loc[(period,22,'H152_P22'),'m17']
 def token(value,precision):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)
 token(channels.loc[(22,'x2'),'mean_x'],5);token(channels.loc[(22,'x2'),'mean_abs'],6);assert channels.loc[(5,'x2'),'mean_abs']==0;token(channels.loc[(1,'x2'),'mean_abs'],7)
 t=summary.loc[('H504_P22','T2019',22)];f=summary.loc[('H504_P22','full',22)];g=groups.loc[groups.rule.eq('H504_P22')&groups.h.eq(22)]
 test=g.loc[g.period.eq('T2019')];full=g.loc[g.period.eq('full')]
 def group(p,axis,key):return p.loc[p.axis.eq(axis)&p.key.eq(key)].iloc[0]
 assert t.fixed==t.new==0;assert int(test.loc[test.axis.eq('month'),'dq'].lt(0).sum())==3 and int(test.loc[test.axis.eq('ticker'),'dq'].lt(0).sum())==2
 for axis,key in [('state','0'),('state','2'),('month','2019-08'),('month','2019-11'),('ticker','VTBR'),('ticker','OGKB')]:token(group(test,axis,key).dq,6)
 assert 0<(t.rmse-t.rmse0)*1e4<.001 and 0<(t.mae-t.mae0)*1e4<.001
 assert f.fixed==35 and f.new==0
 for key in ('many','rest'):token(group(full,'shock',key).dq,6)
 token((f.rmse-f.rmse0)*1e4,5);token((f.mae-f.mae0)*1e4,5)
 for axis,count in [('month',23),('year',2),('ticker',6)]:assert int(full.loc[full.axis.eq(axis),'dq'].lt(0).sum())==count
 for key in ('2022','2023'):token(group(full,'year',key).dq,5)
 token(100*(f.lrv/f.lrv0-1),1);assert f['mean']<f.mean0;token(100*(1-f['mean']/f.mean0),1);token(f.dm0-f.dm,4)
 fifth=summary.loc[('H504_P22','full',5)];assert fifth.dq<0 and fifth.dmse>0 and fifth.dmae>0;token(abs(fifth.dq),5)
 print('PASS504registered analysis:all3hypotheses fail both required slices;CHANNELS/tails/months/papers/states/RMSE/MAE/NW/DM arithmetic;no additional slices',flush=True)
if __name__=='__main__':audit()
