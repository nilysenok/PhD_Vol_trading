"""Audit only registered K542 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_539/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_539/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_539/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_539/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



a=pd.read_csv(ROOT/'proverka/early_539/decomposition.csv').query("h==1 and branch=='full'").set_index('rule')
for label in ['C','I','P22']:token(a.loc[label,'total'],6)
b=pd.read_csv(ROOT/'proverka/early_539/transitions.csv').query("h==22 and k==22 and branch=='T2019'").iloc[0]
for col in ('brier','brier0','brier_dir'):token(b[col],6)
token(-b.cost,7)
assert b.alerts==3712 and b.false==2598
delta=pd.read_csv(ROOT/'deep_539/DELTA_GROUPS.csv')
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    token(abs(score.loc[(period,22,'H539_P5'),'m17']-ref),6)
    if period!='T2019':token(old.loc[(period,5,'H530_P22'),'m17']-score.loc[(period,5,'H539_P5'),'m17'],6)
    if period!='full_bez2022':
        x=delta.query('period==@period and h==22 and rule=="H539_P5" and axis=="ticker"')
        assert x.dq.lt(0).sum()==(8 if period=='T2019' else 9)
        assert old.loc[(period,1,'H530_P22'),'m17']<score.loc[(period,1,'H539_P5'),'m17']
print('PASS inner comparisons and H530_P22')
f=s.loc[('H539_P5','full',22)]
t=s.loc[('H539_P5','T2019',22)]
q=g.loc[g.rule.eq('H539_P5')&g.h.eq(22)]
for axis,count in [('ticker',12),('month',55),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==239 and f.new==47 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',3),('direction',0),('shock',0)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert {names.idxmax(),names.idxmin()}=={'MTLR','PHOR'}
assert t.fixed==6 and t.new==13 and t.mae>t.mae0 and t.rmse>t.rmse0
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_539.csv').set_index(['rule','period','h']).loc[('H539_P5','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS DEEP/D0')
from joint539 import j,base
token(j.oracle,6)
token(base.iloc[0]-.310,6)
for x in [min(j.c12,j.c13,j.c23),max(j.c12,j.c13,j.c23)]:token(x,3)
assert 'направлениях рынка' not in text
print('PASS JOINT and direction')
