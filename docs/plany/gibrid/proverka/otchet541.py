"""Check only published K544 analysis against audited tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_541/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_541/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_530/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_541/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_541/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_541/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

s=pd.read_csv(ROOT/'proverka/early_541/support.csv').set_index(['branch','ticker'])
assert s.groupby('branch')[['valid','flat','returned','pairs','events']].sum().loc[['full','T2019']].values.tolist()==[[4201,73,225,3848,38],[4303,36,299,4235,19]]
assert s.loc[('full','LSRG'),'events']==s.loc[('full','PHOR'),'events']==15
assert s.loc[('T2019','LSRG'),'events']==17 and s.loc[('T2019','OGKB'),'events']==2
assert s.loc[('T2019',slice(None)),'events'].sum()==19
assert s.loc[(slice(None),'MTLR'),'flat'].eq(0).all()
d=pd.read_csv(ROOT/'proverka/early_541/diagnostics.csv');z=d.loc[d.h.eq(22)&d.k.eq(22)];assert z.available.sum()==7686 and z.changed.sum()==0
v=pd.read_csv(ROOT/'proverka/early_541/validation.csv').set_index(['branch','block','h','k'])
p=pd.read_csv(ROOT/'proverka/early_541/decomposition.csv').set_index(['branch','h','rule'])
pl=pd.read_csv(ROOT/'proverka/early_541/placebo.csv').set_index(['branch','h','k','variant'])
q=v.loc[('full','2016',22,63)];token(q.diagonal-q.model,9)
q=v.loc[('T2019','2018',22,63)];assert q.model>q.diagonal and p.loc[('T2019',22,'P63'),'personal']>p.loc[('T2019',22,'I'),'personal']
assert pl.loc[('T2019',22,63,'skip'),'model']<q.model
for branch,year in [('full','2016'),('T2019','2018')]:
 for k in (5,22,63):
  q=v.loc[(branch,year,22,k)];assert q.model<q.control
for rule in ('C','I'):token(p.loc[('full',22,rule),'personal'],6)
for period in ('full','T2019'):
 values=[score.loc[(period,22,f'H541_P{k}'),'m17'] for k in (5,22,63)]
 assert len({f'{x:.6f}' for x in values})==1
rule='H541_P22'
for period,precision in [('full',6),('full_bez2022',6),('T2019',6)]:
 diff=score.loc[(period,22,rule),'m17']-old.loc[(period,22,'H530_P22'),'m17']
 token(-diff if period!='T2019' else diff,precision)
z=delta.loc[delta.h.eq(22)&delta.rule.eq(rule)]
for period,n in [('full',17),('T2019',8)]:assert z.loc[z.period.eq(period)&z.axis.eq('ticker'),'dq'].lt(0).sum()==n
years=z.loc[z.period.eq('full')&z.axis.eq('year')].set_index('key').dq
token(years.loc['2022'],6);assert years.loc['2020']>0 and years.loc['2023']>0
names=z.loc[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='LSRG'
for period in ('full','T2019'):assert score.loc[(period,1,rule),'m17']>old.loc[(period,1,'H530_P22'),'m17']
assert score.loc[('T2019',5,rule),'m17']>old.loc[('T2019',5,'H530_P22'),'m17']
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
g=groups.loc[groups.rule.eq(rule)&groups.h.eq(22)]
for period,counts in [('full',dict(year=6,month=71,ticker=11,state=3)),('T2019',dict(month=6,ticker=5,state=0))]:
 for axis,n in counts.items():assert g.loc[g.period.eq(period)&g.axis.eq(axis),'dq'].lt(0).sum()==n
assert (g.loc[g.period.eq('T2019')&g.axis.eq('shock'),'dq']>0).all()
months=g.loc[g.period.eq('full')&g.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
months=g.loc[g.period.eq('T2019')&g.axis.eq('month')].set_index('key').dq
assert {months.idxmin(),months.idxmax()}=={'2019-01','2019-12'}
assert f.fixed==136 and f.new==111 and t.fixed==4 and t.new==19
assert t.mae<t.mae0 and t.rmse>t.rmse0
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token((t.mae0-t.mae)*1e4,5);token((t.rmse-t.rmse0)*1e4,5)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_541.csv').set_index(['rule','period','h']).loc[(rule,'full',22)]
token(d0.p2,6);token(d0.p2_hln,6);token(d0.p_boot,4)
print('PASS K544 ANALIZ support, early controls and decomposition, comparative effects, shock groups, metrics and D0; no new cuts')
