"""Verify only claims published in ANALIZ538, without new cuts."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_538/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_538/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_538/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_538/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_538/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

support=pd.read_csv(ROOT/'proverka/early_538/support.csv')
assert support.rows.tolist()==[4284,4318] and support.available.tolist()==[4134,4307]
e=pd.read_csv(ROOT/'proverka/early_538/validation.csv').set_index(['branch','block','h','k'])
p=pd.read_csv(ROOT/'proverka/early_538/decomposition.csv').set_index(['branch','h','rule'])
for branch,year in [('full','2016'),('T2019','2018')]:
 q=e.loc[(branch,year,1,22)];assert q.diagonal<q.control;token(q.control-q.diagonal,6);token(q.model-q.diagonal,6)
 comp=p.loc[(branch,1,'I')]-p.loc[(branch,1,'C')]
 assert comp['market' if branch=='full' else 'personal']<0
q=e.loc[('T2019','2018',22,5)];token(q.diagonal-q.model,6);token(q.diagonal-q.control,6)
comp=p.loc[('T2019',22,'I')]-p.loc[('T2019',22,'C')];assert comp.personal>0
q=e.loc[('full','2016',22,5)];assert q.model>q.diagonal and q.model>q.control
for h in (1,5,22):token(old.loc[('T2019',h,'H530_P22'),'m17']-score.loc[('T2019',h,'H538_P5'),'m17'],6)
for period,n in [('full',4),('T2019',11)]:
 z=delta.loc[delta.period.eq(period)&delta.h.eq(22)&delta.rule.eq('H538_P5')&delta.axis.eq('ticker')];assert z.dq.lt(0).sum()==n
 if period=='full':token(score.loc[(period,22,'H538_P5'),'m17']-old.loc[(period,22,'H530_P22'),'m17'],6)
for k in (5,22,63):assert score.loc[('full_bez2022',22,f'H538_P{k}'),'m17']>old.loc[('full_bez2022',22,'H530_P22'),'m17']
f=summary.loc[('H538_P5','full',22)];t=summary.loc[('H538_P5','T2019',22)]
token(-f.dq,5);token(t.dq,5)
g=groups.loc[groups.rule.eq('H538_P5')&groups.h.eq(22)]
for period,counts in [('full',dict(year=6,month=73,ticker=9,state=3)),('T2019',dict(month=7,ticker=6,state=1))]:
 for axis,n in counts.items():assert g.loc[g.period.eq(period)&g.axis.eq(axis),'dq'].lt(0).sum()==n
shock=g[g.axis.eq('shock')].set_index(['period','key'])
token(-shock.loc[('full','many'),'dq'],5);token(shock.loc[('full','rest'),'dq'],5)
token(shock.loc[('T2019','single'),'dq'],5);token(shock.loc[('T2019','few'),'dq'],5)
months=g.loc[g.period.eq('full')&g.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==140 and f.new==110 and t.fixed==3 and t.new==17
names=g.loc[g.period.eq('T2019')&g.axis.eq('ticker')].set_index('key').dq
assert names.idxmax()=='MTLR' and names.idxmin()=='PHOR'
assert t.mae<t.mae0 and t.rmse>t.rmse0
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_538.csv').set_index(['rule','period','h']).loc[('H538_P5','full',22)]
token(d0.p2,5);token(d0.p2_hln,5);token(d0.p_boot,4);token(100*d0.max_abs_share,0)
print('PASS K541 ANALIZ published support, early controls/decomposition, comparative effects, shock groups, metrics and D0; no new cuts')
