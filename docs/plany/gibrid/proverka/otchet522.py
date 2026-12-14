"""Audit only registered K525 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_522/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_522/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_522/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_522/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_517/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



ab=pd.read_csv(ROOT/'g006/checks/a522/counts.csv')
assert len(ab)==85 and ab.loc[ab.end.eq('2026-02-03'),'no_cross'].sum()==6052
diag=pd.read_csv(ROOT/'proverka/early_522/diagnostics.csv')
q=diag.query('branch=="T2019" and k==22')
assert q.mixed.sum()==8148 and q.n.sum()==12478
token(old.loc[('T2019',22,'H517_P22'),'m17'],6)
for rule in ('H522_P5','H522_P22','H522_P63'):
    token(score.loc[('T2019',22,rule),'m17'],6)
    for period in ('full','full_bez2022'):
        assert score.loc[(period,22,rule),'m17']>old.loc[(period,22,'H517_P22'),'m17']
for period in ('full','T2019'):
    for h in (1,5):
        assert score.loc[(period,h,'H522_P22'),'m17']<old.loc[(period,h,'H517_P22'),'m17']
print('PASS A522, H517 and validation coverage')
f=s.loc[('H522_P22','full',22)]
t=s.loc[('H522_P22','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H522_P22')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',57),('year',6)]:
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
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_522.csv').set_index(['rule','period','h']).loc[('H522_P22','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
