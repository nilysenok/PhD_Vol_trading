"""K554 published ANALIZ claims only, no added cuts."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_551/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_551/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_550/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_551/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_551/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_551/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

t=pd.read_csv(ROOT/'proverka/early_551/timing.csv').set_index(['branch','h','k']).sort_index()
assert (t.loc[(slice(None),5,slice(None)),'advantage']>0).all()
assert (t.loc[('full',22,slice(None)),'advantage']>0).all() and (t.loc[('T2019',22,slice(None)),'advantage']<0).all()
a=t.loc[('T2019',22,5)];token(-a.own,6);token(-a.placebo,6);token(-a.advantage,6)
v=pd.read_csv(ROOT/'proverka/early_551/validation.csv',dtype={'block':str});outer=v[v.block.isin(['2016','2018'])]
assert len(outer)==18 and (outer.model>outer.diagonal).all()
p=pd.read_csv(ROOT/'proverka/early_551/decomposition.csv').set_index(['branch','h','rule'])
dif=p.loc[('T2019',22,'P63')]-p.loc[('T2019',22,'I')];token(-dif.market,6);token(dif.personal,6)
dif=p.loc[('full',22,'P63')]-p.loc[('full',22,'I')];assert dif.market>0 and dif.personal>0
d=pd.read_csv(ROOT/'proverka/early_551/diagnostics.csv');assert d[d.h.eq(22)&d.k.eq(63)].groupby('branch').veto.sum().loc[['full','T2019']].tolist()==[21,59]
for period in ('full','T2019'):
 for h,sign in [(1,1),(5,-1)]:token(sign*(score.loc[(period,h,'H551_P5'),'m17']-old.loc[(period,h,'H550_P5'),'m17']),6)
rule='H551_P63';z=delta.loc[delta.h.eq(22)&delta.rule.eq(rule)]
for period,sign in [('full',1),('T2019',-1)]:token(sign*z[z.period.eq(period)&z.axis.eq('year')].dq.sum(),6)
for period,counts in [('full',dict(year=5,month=72,ticker=5)),('T2019',dict(month=5,ticker=11,state=3))]:
 for axis,n in counts.items():assert z.loc[z.period.eq(period)&z.axis.eq(axis),'dq'].lt(0).sum()==n
q=z[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key');token(q.loc['MTSS','dq'],6);token(q.loc['MTLR','dq'],6)
q=z[z.period.eq('T2019')&z.axis.eq('shock')].set_index('key');token(-q.loc['rest','dq'],6);token(q.loc['few','dq'],6)
q=z[z.period.eq('full')&z.axis.eq('year')].set_index('key');token(q.loc['2022','dq'],6)
q=z[z.period.eq('full')&z.axis.eq('month')].set_index('key');token(q.loc['2022-04','dq'],6)
token(old.loc[('full_bez2022',22,'H550_P5'),'m17']-score.loc[('full_bez2022',22,rule),'m17'],6)
f=summary.loc[(rule,'full',22)];q=summary.loc[(rule,'T2019',22)]
assert f.fixed==233 and f.new==49 and q.fixed==8 and q.new==13
token(-f.dq,6);token(q.dq,6)
for key in ('rmse0','rmse','mae0','mae'):token(f[key],6)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
token(f.dm0,3);token(f.dm,3)
print('PASS K554 ANALIZ18timing,decompositions,veto,delta groups550P5,baseline152andDM; no new cuts')
