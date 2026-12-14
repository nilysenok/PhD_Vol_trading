"""Audit only registered K534 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_531/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_531/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_531/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_531/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_531/decomposition.csv').query('h==22').set_index(['branch','rule'])
for b in ('full','T2019'):
    z=d.loc[(b,'I')]-d.loc[(b,'P5')]
    token(abs(z.total),6)
    assert z.market*z.personal<0
    if b=='T2019':
        token(z.market,6)
        token(-z.personal,6)
delta=pd.read_csv(ROOT/'deep_531/DELTA_GROUPS.csv')
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    token((score.loc[(period,22,'H531_P5'),'m17']-ref)*(-1 if period=='T2019' else 1),6)
    if period!='full_bez2022':
        x=delta.query('period==@period and h==22 and rule=="H531_P5" and axis=="ticker"')
        assert x.dq.lt(0).sum()==(8 if period=='T2019' else 4)
        for k in (22,63):
            a=abs(score.loc[(period,22,f'H531_P{k}'),'m17']-ref)
            print(period,k,a)
            assert a<=.000030
for rule in ('H531_P5','H531_P22','H531_P63'):
    for day,goal in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
        assert sum(score.loc[(day,h,rule),'m17']<=g for h,g in zip((1,5,22),goal))==(2 if day=='full' else 0)
print('PASS annual gaps and H530_P22 comparisons')
f=s.loc[('H531_P5','full',22)]
t=s.loc[('H531_P5','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H531_P5')&g.h.eq(22)]
for axis,count in [('ticker',10),('month',71),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==139 and f.new==114 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',6),('month',7),('state',0)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
assert t.fixed==4 and t.new==18
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_531.csv').set_index(['rule','period','h']).loc[('H531_P5','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
