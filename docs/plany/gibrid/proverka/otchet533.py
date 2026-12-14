"""Audit only registered K536 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_533/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_533/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_533/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_533/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_533/decomposition.csv').query('h==22').set_index(['branch','rule'])
for b in ('full','T2019'):
    z=d.loc[(b,'C')]-d.loc[(b,'P5')]
    token(abs(z.total),6)
    if b=='T2019':
        token(z.market,6)
        token(-z.personal,6)
events=pd.read_csv(ROOT/'proverka/early_533/events.csv').set_index(['branch','h'])
ev=events.loc[('T2019',22)]
for k in ('mae5','mae22','mae63'):token(ev[k],4)
for k in ('brier','brier0'):token(ev[k],6)
assert (ev.known,ev.events,ev.dates,ev.continued,ev.alerts)==(3822,351,178,64,0)
f5=events.loc[('full',5)]
assert (f5.alerts,f5['false'])==(32,30)
token(f5.cost,6)
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    token((score.loc[(period,22,'H533_P5'),'m17']-ref)*(1 if period=='full_bez2022' else -1),6)
token(score.loc[('full',1,'H533_P5'),'m17']-old.loc[('full',1,'H530_P22'),'m17'],6)
print('PASS annual gaps and H530_P22 comparisons')
f=s.loc[('H533_P5','full',22)]
t=s.loc[('H533_P5','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H533_P5')&g.h.eq(22)]
for axis,count in [('ticker',12),('month',56),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==238 and f.new==50 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',2),('state',1)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
assert t.fixed==6 and t.new==13
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_533.csv').set_index(['rule','period','h']).loc[('H533_P5','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
