"""Audit only registered K527 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_524/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_524/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_524/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_524/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_522/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)




early=pd.read_csv(ROOT/'proverka/early_524/validation.csv')
for t in ('2016','2018'):
    z=early.query('block==@t and k==63 and h==22').iloc[0]
    token(z.diagonal-z.model,6)
    token(round(z.diagonal-z.model,6)+round(z.model-z.control,6),6)
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H522_P5'),'m17']
    token((score.loc[(period,22,'H524_P63'),'m17']-ref)*(-1 if period=='T2019' else 1),6)
    if period!='full_bez2022':
        for name in ('H524_P5','H524_P22'):
            assert score.loc[(period,22,name),'m17']>ref
print('PASS annual gaps and H522_P5 comparisons')
f=s.loc[('H524_P63','full',22)]
t=s.loc[('H524_P63','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H524_P63')&g.h.eq(22)]
for axis,count in [('ticker',12),('month',58),('year',5),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==217 and f.new==69 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(f["mean"]/f.mean0,3)
token(f.lrv/f.lrv0,3)
for axis,count in [('ticker',4),('month',5),('state',1)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
names=q.loc[q.period.eq('full')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='SBER' and names.idxmax()=='LKOH'
assert t.fixed==6 and t.new==15
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_524.csv').set_index(['rule','period','h']).loc[('H524_P63','full',22)]
token(d.p2,4)
token(d.p2_hln,4)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
