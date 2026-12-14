"""Audit only registered K524 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_521/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_521/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_521/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_521/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_517/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



early=pd.read_csv(ROOT/'proverka/early_521/validation.csv')
diag=pd.read_csv(ROOT/'proverka/early_521/diagnostics.csv')
for year in ('2016','2018'):
    z=early.query('block==@year and h==22 and k==22').iloc[0]
    token(z.control-z.model,6)
a=diag.query('branch=="T2019" and k==63').changed.sum()
n=early.query('block=="2018" and k==63').n.sum()
assert (a,n)==(164,12478) and str(a) in text and str(n) in text
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H517_P22'),'m17']
    token((score.loc[(period,22,'H521_P22'),'m17']-ref)*(-1 if period=='full_bez2022' else 1),6)
    if period=='full':
        assert abs(score.loc[(period,22,'H521_P63'),'m17']-ref)<1e-6
    if period!='full_bez2022':
        token((score.loc[(period,22,'H521_P5'),'m17']-ref)*(-1 if period=='T2019' else 1),6)
for h in (1,5):
    token(old.loc[('T2019',h,'H517_P22'),'m17']-score.loc[('T2019',h,'H521_P22'),'m17'],6)
    assert s.loc[('H521_P22','T2019',h),'dq']>0
j=pd.read_csv(ROOT/'deep_521/JOINT.csv').query('k==22 and period=="T2019" and h==22').iloc[0]
c=j[['c12','c13','c23']]
token(c.min(),4)
token(c.max(),4)
token(j.oracle,6)
token(score.loc[('T2019',22,'H521_P22'),'m17']-s.loc[('H521_P22','T2019',22),'dq']-.310,6)
print('PASS JOINT, H517 and validation coverage',a,n)
f=s.loc[('H521_P22','full',22)]
t=s.loc[('H521_P22','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H521_P22')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',67),('year',6)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==193 and f.new==70 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',4),('month',4)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
assert len(shock)==4 and shock.dq.gt(0).all()
assert t.fixed==9 and t.new==12
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_521.csv').set_index(['rule','period','h']).loc[('H521_P22','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
