"""Audit only registered K545 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_542/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_542/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_542/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_542/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



a=pd.read_csv(ROOT/'proverka/early_542/support.csv')
for name,v in [('LSRG',[226,170]),('PHOR',[221,77]),('MTLR',[41,5])]:
    assert a.query('ticker==@name').missing.tolist()==v
b=pd.read_csv(ROOT/'proverka/early_542/decomposition.csv').query('h==22').set_index(['branch','rule'])
for year in ('full','T2019'):
    for k in (5,22,63):assert b.loc[(year,'P'+str(k))].total>b.loc[(year,'C')].total
    x=b.loc[(year,'P5')]-b.loc[(year,'I')]
    assert x.personal>0 and x.total>0
    if year=='full':assert x.market>0
    else:
        assert x.market<0
        for label in ('C','I'):
            row=b.loc[(year,label)]
            token(row.personal,6)
            token(row.market,6)
delta=pd.read_csv(ROOT/'deep_542/DELTA_GROUPS.csv',dtype={'key':str})
for period in ('full','T2019','full_bez2022'):
    ref=old.loc[(period,22,'H530_P22'),'m17']
    loss=score.loc[(period,22,'H542_P5'),'m17']-ref
    token(abs(loss),6)
    if period=='full_bez2022':assert loss>0
    else:
        assert loss<0
        for h in (1,5):
            gain=old.loc[(period,h,'H530_P22'),'m17']-score.loc[(period,h,'H542_P5'),'m17']
            assert gain>0
            if period=='full':token(gain,6)
        x=delta.query('period==@period and h==22 and rule=="H542_P5" and axis=="ticker"')
        assert x.dq.lt(0).sum()==10
years=delta.query('period=="full" and h==22 and rule=="H542_P5" and axis=="year"').set_index('key').dq
assert set(years[years>0].index)=={'2020','2023','2025'}
token(-years.loc['2022'],6)
f=s.loc[('H542_P5','full',22)]
t=s.loc[('H542_P5','T2019',22)]

q=g.loc[g.rule.eq('H542_P5')&g.h.eq(22)]
for axis,count in [('ticker',10),('month',71),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==136 and f.new==113 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',6),('month',6),('state',0)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR'
assert t.fixed==4 and t.new==19
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_542.csv').set_index(['rule','period','h']).loc[('H542_P5','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS groups, D0 and DM arithmetic. Global totals separate.')
assert names.loc['PHOR']<0
token((t.rmse-t.rmse0)*1e4,5)
token((t.mae0-t.mae)*1e4,5)
assert q.query('period=="T2019" and axis=="shock"').dq.gt(0).all()
j=pd.read_csv(ROOT/'deep_542/JOINT.csv').query('period=="T2019" and k==5 and h==22').iloc[0]
token(j.c23,6)
token(score.loc[('T2019',22,'H542_P5'),'m17']-t.dq-j.oracle,6)
print('PASS QLIKE comparisons and JOINT')
