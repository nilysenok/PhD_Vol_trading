"""Audit only registered K521 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_518/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_518/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_518/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_518/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_517/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H517_P22'),'m17']
    token(ref,6)
    token(score.loc[(period,22,'H518_P5'),'m17'],6)
    for k in (5,22,63):
        value=score.loc[(period,22,f'H518_P{k}'),'m17']
        assert (value<ref)==(period=='T2019' or (k==5 and period=='full'))
f=s.loc[('H518_P5','full',22)]
t=s.loc[('H518_P5','T2019',22)]
token(-f.dq,5)
token(t.dq,5)
q=g.loc[g.rule.eq('H518_P5')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',55),('year',5)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==213 and f.new==71 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis in ('ticker','month'):
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==4
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
assert len(shock)==4 and shock.loc[shock.dq.lt(0),'key'].tolist()==['many']
assert t.fixed==10 and t.new==12
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_518.csv').set_index(['rule','period','h']).loc[('H518_P5','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
early=pd.read_csv(ROOT/'proverka/early_518/validation.csv')
for (k,h),z in early.groupby(['k','h']):
    success=True
    for b,x in z.groupby('branch'):
        better=x.model<x.control
        within=x.block.str.contains('Q')
        assert within.sum()==(4 if b=='full' else 12)
        assert better[~within].all()==(h==22 or b=='full')
        success=success and better[~within].all() and better[within].mean()>.5
    assert not success
print('PASS K521 early status, signs, groups, error measures, D0 and DM arithmetic. Global totals separate.')
