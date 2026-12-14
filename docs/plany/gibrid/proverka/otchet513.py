"""Registered early and final 513 prose arithmetic, no new evaluations."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'


def audit():
 text=(ROOT/'deep_513/ANALIZ.md').read_text();s=pd.read_csv(ROOT/'deep_513/SUMMARY.csv').set_index(['rule','period','h']);g=pd.read_csv(ROOT/'deep_513/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_513/REZ.csv').set_index(['period','h','pravilo']);old=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo']);dm=pd.read_csv(ROOT/'krug_513/ZNACH.csv').set_index(['period','h','pravilo'])
 def token(value,precision):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)
 early=pd.read_csv(ROOT/'proverka/early_513/validation.csv');flags=pd.read_csv(ROOT/'proverka/early_513/CRITERIA.csv')
 assert not flags.passes_20.any()
 for k in (5,22,63):
  assert early.loc[early.h.eq(22)&early.k.eq(k)&early.branch.eq('full')&early.block.eq('2016'),'delta'].iloc[0]>0
  assert early.loc[early.h.eq(22)&early.k.eq(k)&early.branch.eq('T2019')&early.block.eq('2018'),'delta'].iloc[0]<0
  for h in (1,5,22):assert score.loc[('T2019',h,f'H513_P{k}'),'m17']>old.loc[('T2019',h,'H152_P22'),'m17']
 f=s.loc[('H513_P22','full',22)];t=s.loc[('H513_P22','T2019',22)];q=g.loc[g.rule.eq('H513_P22')&g.h.eq(22)]
 assert f.fixed==236 and f.new==50
 for axis,count in [('ticker',12),('month',53),('year',6)]:assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
 assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
 token(score.loc[('full_bez2022',22,'H513_P22'),'m17'],6)
 token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
 token(100*(f['mean']/f.mean0-1),2);token(100*(f.lrv/f.lrv0-1),2);assert f.dm<f.dm0
 token(dm.loc[('full',22,'H513_P22'),'p2'],6);token(dm.loc[('full',22,'H513_P22'),'p2_hln'],6)
 boot=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_513.csv').set_index(['rule','period','h'])
 token(boot.loc[('H513_P22','full',22),'p_boot'],4)
 for axis,count in [('ticker',3),('month',2)]:assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 paper=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
 assert paper.idxmin()=='PHOR' and paper.idxmax()=='MTLR'
 def group(axis,key):return q.loc[q.period.eq('T2019')&q.axis.eq(axis)&q.key.eq(key)].iloc[0]
 assert group('shock','many').dq<0 and group('shock','rest').dq>0 and group('state','0').dq>0
 assert t.fixed==6 and t.new==12 and t.dmae>0 and t.dmse>0
 print('PASS513 analysis: early criterion20, validation signs, all9 T2019 comparisons, group counts/extrema, metric changes and p values; interpretation and other reviews not independently established here')


if __name__=='__main__':audit()
