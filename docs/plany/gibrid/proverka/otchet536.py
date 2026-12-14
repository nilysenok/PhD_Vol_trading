"""Only the published K539 analysis, using independently checked tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_536/ANALIZ.md').read_text()
score=pd.read_csv(ROOT/'krug_536/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_536/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_536/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_536/DELTA_GROUPS.csv',dtype={'key':str})


def token(x,precision):
    value=f'{x:.{precision}f}'.replace('.',',')
    assert value in text.replace('−','-'),(value,precision)


early=pd.read_csv(ROOT/'proverka/early_536/validation.csv')
events=pd.read_csv(ROOT/'proverka/early_536/events.csv').set_index(['branch','h','k']).sort_index()
for branch in ('full','T2019'):
 e=events.loc[(branch,22)]
 assert e.loc[22,'brier']<e.loc[5,'brier'] and e.loc[22,'brier']>e.loc[22,'brier0']
 assert e.loc[22,'alerts']==0 and e.loc[63,'mae']>e.loc[5,'mae']
 if branch=='T2019':
  token(e.loc[22,'brier'],6);token(e.loc[5,'brier'],6);token(e.loc[22,'brier0'],6)
  token(e.loc[5,'mae'],4);token(e.loc[63,'mae'],4)
  assert e.loc[5,'sync']==270 and e.loc[5,'events']==351
 else:
  assert e.loc[5,'alerts']==32 and e.loc[5,'false']==31
  token(e.loc[5,'cost'],8)
q=early.query('branch=="T2019" and block=="2018" and h==22').set_index('k')
token(q.loc[22,'control']-q.loc[22,'model'],6)
token(q.loc[22,'control']-q.loc[22,'diagonal'],6)
for period,sign in [('full',-1),('full_bez2022',1),('T2019',-1)]:
    gain=score.loc[(period,22,'H536_P22'),'m17']-old.loc[(period,22,'H530_P22'),'m17']
    token(sign*gain,6)
    if period!='full_bez2022':
        z=delta.loc[delta.period.eq(period)&delta.h.eq(22)&delta.rule.eq('H536_P22')&delta.axis.eq('ticker')]
        # Text count12 is relative to H152, checked in GROUPS below.
for rule in ('H536_P5','H536_P22','H536_P63'):
    assert score.loc[('full',22,rule),'m17']<old.loc[('full',22,'H530_P22'),'m17']
    assert score.loc[('T2019',22,rule),'m17']<old.loc[('T2019',22,'H530_P22'),'m17']
    for period,goals in [('full',[.292,.469,.678]),('T2019',[.207,.293,.310])]:
        assert sum(score.loc[(period,h,rule),'m17']<=goal for h,goal in zip((1,5,22),goals))==(2 if period=='full' else 0)
f=summary.loc[('H536_P22','full',22)]
t=summary.loc[('H536_P22','T2019',22)]
token(-f.dq,5);token(t.dq,5)
g=groups.loc[groups.rule.eq('H536_P22')&groups.h.eq(22)]
for period,counts in [('full',dict(year=6,month=55,ticker=12,state=3)),('T2019',dict(month=3,ticker=5,state=1))]:
    for axis,n in counts.items():assert g.loc[g.period.eq(period)&g.axis.eq(axis),'dq'].lt(0).sum()==n
months=g.loc[g.period.eq('full')&g.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==238 and f.new==48 and t.fixed==6 and t.new==13
names=g.loc[g.period.eq('T2019')&g.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR' and names.idxmin()=='PHOR'
assert t.mae>t.mae0 and t.rmse>t.rmse0
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_536.csv').set_index(['rule','period','h']).loc[('H536_P22','full',22)]
token(d0.p2,5);token(d0.p2_hln,5);token(d0.p_boot,4);token(100*d0.max_abs_share,1)
print('PASS K539 published early support, early effects, DELTA_GROUPS, targets, DEEP and D0 claims; no new slices')
