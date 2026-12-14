"""Audit only registered K531 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_528/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_528/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_528/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_528/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_152/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_528/decomposition.csv').query('h==22').set_index(['branch','rule'])
for branch in ('full','T2019'):
    a=d.loc[(branch,'P22')]-d.loc[(branch,'C')]
    assert abs(a.personal)<.0013
    token(abs(a.market),6)
i=d.loc[('T2019','I')]-d.loc[('T2019','C')]
token(-i.total,6)
token(i.personal,6)
a=score.loc[('full_bez2022',22,'H528_P22'),'m17']
assert a<old.loc[('full_bez2022',22,'H152_P22'),'m17']
token(a,6)
for rule in ('H528_P5','H528_P22','H528_P63'):
    for day,goal in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
        assert sum(score.loc[(day,h,rule),'m17']<=g for h,g in zip((1,5,22),goal))==(2 if day=='full' else 0)
print('PASS annual gaps and H152_P22 comparisons')
f=s.loc[('H528_P22','full',22)]
t=s.loc[('H528_P22','T2019',22)]
token(-f.dq,6)

q=g.loc[g.rule.eq('H528_P22')&g.h.eq(22)]
for axis,count in [('ticker',8),('month',75),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==143 and f.new==98 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',7),('state',1)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
token((t.rmse-t.rmse0)*1e4,4)
token((t.mae0-t.mae)*1e4,4)
assert t.fixed==4 and t.new==19
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_528.csv').set_index(['rule','period','h']).loc[('H528_P22','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
