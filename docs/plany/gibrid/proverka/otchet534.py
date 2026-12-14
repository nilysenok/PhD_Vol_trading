"""Only the published K535 analysis, using independently checked tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_534/ANALIZ.md').read_text()
score=pd.read_csv(ROOT/'krug_534/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_534/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_534/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_534/DELTA_GROUPS.csv',dtype={'key':str})


def token(x,precision):
    value=f'{x:.{precision}f}'.replace('.',',')
    assert value in text,(value,precision)


early=pd.read_csv(ROOT/'proverka/early_534/validation.csv')
old_early=pd.read_csv(ROOT/'proverka/early_532/validation.csv')
pd.testing.assert_frame_equal(early,old_early,rtol=1e-12,atol=1e-14)
calendar=pd.read_csv(ROOT/'proverka/CALENDAR_534.csv',parse_dates=['first'])
fcal=calendar.loc[calendar.period.eq('full')]
assert fcal['first'].eq(pd.Timestamp('2022-03-24')).all()
assert fcal.n.eq(39488).all() and fcal.changed.min()==12424 and fcal.changed.max()==14758
assert calendar.loc[calendar.period.eq('T2019'),'changed'].eq(0).all()
assert calendar.loc[calendar.period.eq('T2019'),'maximum'].eq(0).all()
assert fcal.loc[fcal.h.eq(22),'dq'].abs().max()<3e-6
assert fcal.loc[fcal.h.eq(5),'dq'].max()<.0000745
support=pd.read_csv(ROOT/'proverka/early_534/support.csv')
assert support.loc[support.year.eq(2016),'available'].eq(0).all()
assert support.loc[support.year.eq(2018),'available'].eq(149).all()
q=early.query('branch=="T2019" and block=="2018" and h==22').set_index('k')
assert round(q.loc[5,'diagonal']-q.loc[5,'control'],6)==.000069
assert round(q.loc[5,'model']-q.loc[5,'diagonal'],6)==.000808
token(q.loc[22,'model']-q.loc[22,'diagonal'],6)
assert abs(q.loc[63,'model']-q.loc[63,'diagonal'])<1e-6
for period,sign in [('full',-1),('full_bez2022',-1),('T2019',1)]:
    gain=score.loc[(period,22,'H534_P22'),'m17']-old.loc[(period,22,'H530_P22'),'m17']
    token(sign*gain,6)
    if period!='full_bez2022':
        z=delta.loc[delta.period.eq(period)&delta.h.eq(22)&delta.rule.eq('H534_P22')&delta.axis.eq('ticker')]
        assert z.dq.lt(0).sum()==(14 if period=='full' else 7)
for rule in ('H534_P5','H534_P22','H534_P63'):
    assert score.loc[('full',22,rule),'m17']<old.loc[('full',22,'H530_P22'),'m17']
    assert score.loc[('T2019',22,rule),'m17']>old.loc[('T2019',22,'H530_P22'),'m17']
    for period,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
        assert sum(score.loc[(period,h,rule),'m17']<=goal for h,goal in zip((1,5,22),goals))==(2 if period=='full' else 0)
f=summary.loc[('H534_P22','full',22)]
t=summary.loc[('H534_P22','T2019',22)]
token(-f.dq,5);token(t.dq,5)
g=groups.loc[groups.rule.eq('H534_P22')&groups.h.eq(22)]
for period,counts in [('full',dict(year=6,month=71,ticker=11,state=3)),('T2019',dict(month=6,ticker=5,state=0))]:
    for axis,n in counts.items():assert g.loc[g.period.eq(period)&g.axis.eq(axis),'dq'].lt(0).sum()==n
months=g.loc[g.period.eq('full')&g.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==136 and f.new==111 and t.fixed==4 and t.new==18
names=g.loc[g.period.eq('T2019')&g.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR' and names.idxmin()=='PHOR'
assert t.mae<t.mae0 and t.rmse>t.rmse0
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_534.csv').set_index(['rule','period','h']).loc[('H534_P22','full',22)]
token(d0.p2,5);token(d0.p2_hln,5);token(d0.p_boot,4)
print('PASS K537 published early support, early effects, DELTA_GROUPS, targets, DEEP and D0 claims; no new slices')
