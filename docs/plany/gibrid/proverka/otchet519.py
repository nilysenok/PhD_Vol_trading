"""Audit only registered K521 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_519/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_519/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_519/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_519/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_517/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)


for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H517_P22'),'m17']
    token(ref,6)
    token(score.loc[(period,22,'H519_P22'),'m17'],6)
    for h in (1,5,22):
        if period!='full_bez2022' or h==22:
            assert score.loc[(period,h,'H519_P22'),'m17']<old.loc[(period,h,'H517_P22'),'m17']
    if period=='full':
        token(ref-score.loc[(period,22,'H519_P5'),'m17'],9)
        token(ref-score.loc[(period,22,'H519_P63'),'m17'],6)
    if period=='T2019':
        token(score.loc[(period,22,'H519_P63'),'m17']-ref,9)
early=pd.read_csv(ROOT/'proverka/early_519/validation.csv')
diag=pd.read_csv(ROOT/'proverka/early_519/diagnostics.csv')
for (k,h),z in early.groupby(['k','h']):
    success=True
    for branch,x in z.groupby('branch'):
        better=x.model<x.control
        within=x.block.str.contains('Q')
        assert within.sum()==(4 if branch=='full' else 12)
        if k==22 and h==22:
            assert (x.model[~within]>x.control[~within]).all()
        success=success and better[~within].all() and better[within].mean()>.5
    assert bool(success)==(k==63 and h in (5,22))
a=diag.loc[diag.branch.eq('T2019')&diag.k.eq(63),'available'].sum()
n=early.loc[early.branch.eq('T2019')&early.block.eq('2018')&early.k.eq(63),'n'].sum()
assert (a,n)==(11408,12478) and str(a) in text and str(n) in text
print('PASS H517 and validation coverage',a,n)
f=s.loc[('H519_P22','full',22)]
t=s.loc[('H519_P22','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H519_P22')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',58),('year',6)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==226 and f.new==61 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',4),('month',3)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
assert len(shock)==4 and shock.loc[shock.dq.lt(0),'key'].tolist()==['many']
assert t.fixed==9 and t.new==13
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_519.csv').set_index(['rule','period','h']).loc[('H519_P22','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
