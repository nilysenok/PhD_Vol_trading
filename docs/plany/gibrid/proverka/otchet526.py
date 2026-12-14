"""Audit only registered K529 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_526/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_526/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_526/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_526/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_522/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



early=pd.read_csv(ROOT/'proverka/early_526/validation.csv')
diag=pd.read_csv(ROOT/'proverka/early_526/diagnostics.csv')
for t,h,k in [('2016',22,22),('2018',22,22),('2018',5,5)]:
    z=early.query('block==@t and k==@k and h==@h').iloc[0]
    token(z.control-z.model,6)
    token(z.model-z.diagonal,6)
for k,n in [(5,7948),(22,10019),(63,11196)]:
    rows=diag.query('branch=="T2019" and k==@k')
    assert rows.positive.sum()==n and rows.n.sum()==12478
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H522_P5'),'m17']
    token(ref-score.loc[(period,22,'H526_P5'),'m17'],6)
    if period=='T2019':
        for name in ('H526_P22','H526_P63'):
            token(score.loc[(period,22,name),'m17']-ref,6)
print('PASS annual gaps and H522_P5 comparisons')
f=s.loc[('H526_P5','full',22)]
t=s.loc[('H526_P5','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H526_P5')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',58),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==228 and f.new==60 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),1)
token(100*(f.lrv/f.lrv0-1),1)
for axis,count in [('ticker',4),('month',3),('state',1)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
assert t.fixed==10 and t.new==13
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_526.csv').set_index(['rule','period','h']).loc[('H526_P5','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
