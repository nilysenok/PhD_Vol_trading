"""Audit only registered K540 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_537/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_537/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_537/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_537/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_537/decomposition.csv').query('h==22').set_index(['branch','rule'])
for b in ('full','T2019'):
    z=d.loc[(b,'P5')]-d.loc[(b,'C')]
    token(z.total,6)
    if b=='full':
        a=d.loc[(b,'P22')]-d.loc[(b,'C')]
        assert a.personal<0<a.market
    else:
        token(z.market,6)
        token(d.loc[(b,'P63'),'total']-d.loc[(b,'I'),'total'],6)
        token(d.loc[(b,'I'),'total']-d.loc[(b,'C'),'total'],6)
delta=pd.read_csv(ROOT/'deep_537/DELTA_GROUPS.csv')
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    token((score.loc[(period,22,'H537_P5'),'m17']-ref),6)
    gain=old.loc[(period,5,'H530_P22'),'m17']-score.loc[(period,5,'H537_P5'),'m17']
    print(period,'h5 gain',gain)
    if period!='full_bez2022':
        x=delta.query('period==@period and h==22 and rule=="H537_P5" and axis=="ticker"')
        assert x.dq.lt(0).sum()==(2 if period=='T2019' else 0)
        token(gain,6)
        for k in (22,63):assert score.loc[(period,22,f'H537_P{k}'),'m17']>ref

print('PASS annual gaps and H530_P22 comparisons')
f=s.loc[('H537_P5','full',22)]
t=s.loc[('H537_P5','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H537_P5')&g.h.eq(22)]
for axis,count in [('ticker',7),('month',71),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==131 and f.new==121 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',6),('state',0)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
assert t.fixed==5 and t.new==20
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_537.csv').set_index(['rule','period','h']).loc[('H537_P5','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')

assert names.idxmin()=='PHOR'
assert t.mae<t.mae0 and t.rmse>t.rmse0
assert round(100*d.max_abs_share)==36
shocks=q.query('axis=="shock" and period=="full"').set_index('key')
assert shocks.dq.idxmin()=='many' and shocks.dq.idxmax()=='rest'
shocks=q.query('axis=="shock" and period=="T2019"').set_index('key')
for key in ('single','few'):token(shocks.loc[key,'dq'],5)
print('PASS additional RMSE, MAE and shock margins')
