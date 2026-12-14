"""Audit only registered K543 analysis claims."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_540/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_540/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_540/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_540/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',') in text,(value,precision)



from matched540 import diff
early=ROOT/'proverka/early_540'
for label,year in [('full','2016'),('T2019','2018')]:
    def annual(n):
        return pd.read_csv(early.parent/f'early_{n}/validation.csv').query('block==@year').set_index(['h','k'])
    rows=annual(540)
    support=pd.read_csv(early/'support.csv').query('branch==@label').set_index(['h','k'])
    oldt=pd.read_csv(early.parent/'early_539/transitions.csv').query('branch==@label').set_index(['h','k'])
    for h in (5,22):
        token(rows.loc[(h,22),'model'],6)
        token(support.loc[(h,22),'loss_s'],6)
    for x in (annual(539).loc[(5,22),'model'],oldt.loc[(5,22),'brier'],support.loc[(5,22),'brier_s'],support.loc[(5,22),'brier']):token(x,6)
    assert support.loc[(22,63),'brier']<support.loc[(22,63),'brier_s']
    if year=='2016':
        r=rows.loc[(22,63)]
        assert r.model>max(r.control,r.diagonal)
    for h in (1,5,22):token(abs(diff.loc[(label,h,22)]),6)
    for k in (5,63):assert abs(diff.loc[(label,22,k)])<8e-6
for period in ('extended','full_bez2022'):token(-diff.loc[(period,22,22)],6)
delta=pd.read_csv(ROOT/'deep_540/DELTA_GROUPS.csv',dtype={'key':str}).query('rule=="H540_P22" and h==22')
names=delta.query('period=="T2019" and axis=="ticker"').set_index('key').dq
assert (names<0).sum()==8 and list(names.nsmallest(2).index)==['MTLR','HYDR']
y=delta.query('period=="full" and axis=="year"').set_index('key').dq
assert set(y[y<0].index)=={'2020','2021','2022'} and y.idxmax()=='2023'
print('PASS early and matched comparisons')
f=s.loc[('H540_P22','full',22)]
t=s.loc[('H540_P22','T2019',22)]
q=g.loc[g.rule.eq('H540_P22')&g.h.eq(22)]
for axis,count in [('ticker',12),('month',56),('year',6),('state',3)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==236 and f.new==48 and f.dm<f.dm0
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',5),('month',3),('state',1),('shock',0)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
names=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=="MTLR"
assert t.fixed==6 and t.new==13
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_540.csv').set_index(['rule','period','h']).loc[('H540_P22','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
print('PASS DEEP/D0')
