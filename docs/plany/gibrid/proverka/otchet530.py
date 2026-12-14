"""Audit only registered K533 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_530/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_530/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_530/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_528/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



d=pd.read_csv(ROOT/'proverka/early_530/decomposition.csv').query('h==22').set_index(['branch','rule'])
token((d.loc[('full','I')]-d.loc[('full','C')]).total,6)
p=d.loc[('T2019','P22')]-d.loc[('T2019','I')]
token(-p.personal,6)
token(p.market,6)
for b in ('full','T2019'):
    token((d.loc[(b,'I')]-d.loc[(b,'P63')]).total,6)
diag=pd.read_csv(ROOT/'proverka/early_530/diagnostics.csv')
for k,n in [(5,3943),(22,3932),(63,3934)]:
    assert diag.query('branch=="T2019" and h==22 and k==@k').available.sum()==n
    assert (d.loc[('T2019',f'P{k}')]-d.loc[('T2019','I')]).total<0
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H528_P22'),'m17']
    token((score.loc[(period,22,'H530_P63'),'m17']-ref)*(-1 if period=='full' else 1),6)
token(score.loc[('full',1,'H530_P5'),'m17'],6)
savings=[old.loc[('full',1,'H528_P22'),'m17']-score.loc[('full',1,f'H530_P{k}'),'m17'] for k in (5,22,63)]
print(savings)
assert round(min(savings),4)>=.0040 and round(max(savings),4)<=.0042
for rule in ('H530_P5','H530_P22','H530_P63'):
    for day,goal in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
        assert sum(score.loc[(day,h,rule),'m17']<=g for h,g in zip((1,5,22),goal))==(2 if day=='full' else 0)
print('PASS annual gaps and H528_P22 comparisons')
f=s.loc[('H530_P63','full',22)]
t=s.loc[('H530_P63','T2019',22)]
token(-f.dq,5)

q=g.loc[g.rule.eq('H530_P63')&g.h.eq(22)]
for axis,count in [('ticker',10),('month',72),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==133 and f.new==114 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',6),('month',6)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
token(t.dq,5)
assert t.fixed==4 and t.new==18
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_530.csv').set_index(['rule','period','h']).loc[('H530_P63','full',22)]
token(d.p2,5)
token(d.p2_hln,5)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
