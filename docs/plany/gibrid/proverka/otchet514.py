"""Only figures reported by 514, no additional evaluation."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_514/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_514/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_514/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_514/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_513/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)


for h in (1,5,22):
    for period in ('full','T2019'):
        value=score.loc[(period,h,'H514_P5'),'m17']
        assert value<old.loc[(period,h,'H513_P5'),'m17']
        token(value,6)
token(old.loc[('T2019',22,'H513_P5'),'m17'],6)
token(score.loc[('full_bez2022',22,'H514_P5'),'m17'],6)
f=s.loc[('H514_P5','full',22)]
t=s.loc[('H514_P5','T2019',22)]
token(value-t.dq,6)
token(value-.31,6)
q=g.loc[g.rule.eq('H514_P5')&g.h.eq(22)]
for axis,count in [('ticker',17),('month',71),('year',6)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==162 and f.new==26
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
for axis,count in [('ticker',6),('month',4)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
for axis,best,worst in [('ticker','PHOR','MTLR'),('month','2019-03','2019-12')]:
    values=q.loc[q.period.eq('T2019')&q.axis.eq(axis)].set_index('key').dq
    assert values[best]<0<values[worst], (best,worst,values[best],values[worst])
shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
assert len(shock)==4 and shock.dq.gt(0).all()
assert t.fixed==5 and t.new==10
d=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_514.csv').set_index(['rule','period','h']).loc[('H514_P5','full',22)]
token(d.p2,6)
token(d.p2_hln,6)
token(d.p_boot,4)
early=pd.read_csv(ROOT/'proverka/early_514/validation.csv')
for (k,h),z in early.groupby(['k','h']):
    success=True
    for b,x in z.groupby('branch'):
        better=x.model<x.control
        within=x.block.str.contains('Q')
        assert within.sum()==(4 if b=='full' else 12)
        success=success and better[~within].all() and better[within].mean()>.5
    assert bool(success)==(k==5 or (k==22 and h!=5))
print('PASS K517 early status, goals, signs, groups, error measures, D0 and DM arithmetic. Global totals separate.')
