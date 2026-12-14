"""Audit only registered K538 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_535/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_535/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_535/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_535/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_535/decomposition.csv').query('h==22').set_index(['branch','rule'])
for b in ('full','T2019'):
    z=d.loc[(b,'P5')]-d.loc[(b,'C')]
    if b=='full':
        token(-z.total,6)
        token(z.personal,6)
    else:
        token(z.market,6)
        token(-z.personal,6)
        token(d.loc[(b,'I'),'total']-d.loc[(b,'C'),'total'],6)
delta=pd.read_csv(ROOT/'deep_535/DELTA_GROUPS.csv')
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    token((score.loc[(period,22,'H535_P5'),'m17']-ref)*(-1 if period=='T2019' else 1),6)
    gain=old.loc[(period,5,'H530_P22'),'m17']-score.loc[(period,5,'H535_P5'),'m17']
    print(period,'h5 gain',gain)
    if period!='full_bez2022':
        x=delta.query('period==@period and h==22 and rule=="H535_P5" and axis=="ticker"')
        assert x.dq.lt(0).sum()==(11 if period=='T2019' else 0)
        assert abs(gain-.00026)<.00001
        for k in (22,63):assert score.loc[(period,22,f'H535_P{k}'),'m17']>ref
    else:assert gain<=0
print('PASS annual gaps and H530_P22 comparisons')
f=s.loc[('H535_P5','full',22)]
t=s.loc[('H535_P5','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H535_P5')&g.h.eq(22)]
for axis,count in [('ticker',10),('month',71),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==136 and f.new==107 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',6),('state',1)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
assert t.fixed==4 and t.new==19
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_535.csv').set_index(['rule','period','h']).loc[('H535_P5','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')

assert names.idxmin()=='PHOR'
token((t.mae0-t.mae)*1e4,5)
token((t.rmse-t.rmse0)*1e4,5)
shocks=q.query('axis=="shock" and period=="full"').set_index('key')
assert shocks.loc['many','dq']<0<shocks.loc['rest','dq']
print('PASS additional RMSE, MAE and shock margins')
