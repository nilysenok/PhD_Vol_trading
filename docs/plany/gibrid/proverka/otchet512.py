"""Only figures reported in deep_512, no new evaluations."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'
text=(ROOT/'deep_512/ANALIZ.md').read_text()
s=pd.read_csv(ROOT/'deep_512/SUMMARY.csv').set_index(['rule','period','h'])
g=pd.read_csv(ROOT/'deep_512/GROUPS.csv',dtype={'key':str})
score=pd.read_csv(ROOT/'krug_512/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_510/REZ.csv').set_index(['period','h','pravilo'])


def token(value,precision):
    assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)


for rule in ('P5','P22','P63'):
    name='H512_'+rule
    control='H510_P5' if rule=='P5' else 'H510_P22'
    for period in ['T2019','full_bez2022','full']:
        before=old.loc[(period,22,control),'m17']
        after=score.loc[(period,22,name),'m17']
        if rule=='P22':
            token(before,6)
            token(after,6)
            assert (after<before)==(period!='full')
        elif period!='full':
            assert (after<before)==(period=='T2019')
    assert s.loc[(name,'T2019',22),'dq']>0
f=s.loc[('H512_P22','full',22)]
t=s.loc[('H512_P22','T2019',22)]
q=g.loc[g.rule.eq('H512_P22')&g.h.eq(22)]
for axis,count in [('ticker',16),('month',75),('year',6)]:
    assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
years=q.loc[q.period.eq('full')&q.axis.eq('year')].set_index('key').dq
assert years.idxmin()=='2022' and years.idxmax()=='2020'
assert f.fixed==133 and f.new==66
token((f.rmse-f.rmse0)*1e4,3)
token((f.mae-f.mae0)*1e4,3)
token(100*(f['mean']/f.mean0-1),2)
token(100*(f.lrv/f.lrv0-1),2)
assert f.dm<f.dm0
for axis,count in [('ticker',5),('month',6)]:
    assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
for axis,best,worst in [('ticker','PHOR','MTLR'),('month','2019-01','2019-12')]:
    values=q.loc[q.period.eq('T2019')&q.axis.eq(axis)].set_index('key').dq
    assert values[best]<0<values[worst], (best,worst,values[best],values[worst])
shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
assert len(shock)==4 and shock.dq.gt(0).all()
assert t.fixed==3 and t.new==15 and t.dmae<0 and t.dmse>0
print('PASS K515 §20 controls, selected signs, counts, error metrics and DM arithmetic. D0 and global totals separate.')
