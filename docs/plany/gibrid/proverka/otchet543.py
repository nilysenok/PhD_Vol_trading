"""Only published K546 analysis, independently audited sources/tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_543/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_543/REZ.csv').set_index(['period','h','pravilo'])
old=pd.read_csv(ROOT/'krug_541/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_543/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_543/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_543/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

d=pd.read_csv(ROOT/'proverka/early_543/diagnostics.csv')
assert d.loc[d.h.eq(22)&d.k.eq(5)].groupby('branch').changed.sum().loc[['full','T2019']].tolist()==[994,1380]
p=pd.read_csv(ROOT/'proverka/early_543/decomposition.csv').set_index(['branch','h','rule'])
for branch in ('full','T2019'):
 dif=p.loc[(branch,22,'P5')]-p.loc[(branch,22,'I')]
 assert dif.personal>0 and (dif.market>0 if branch=='full' else dif.market<0)
 dif=p.loc[(branch,22,'P22')]-p.loc[(branch,22,'I')]
 assert dif.personal<0 and dif.market>0
 for rule in ('I','P22'):
  for field in ('market','personal','total'):token(p.loc[(branch,22,rule),field],6)
for branch,names in [('full',{'LSRG'}),('T2019',{'LSRG','OGKB','PHOR'})]:
 z=d.loc[d.branch.eq(branch)&d.h.eq(22)&d.k.eq(63)]
 assert set(z.loc[z.episodes.ge(22),'ticker'])==names
v=pd.read_csv(ROOT/'proverka/early_543/validation.csv',dtype={'block':str})
a=pd.read_csv(ROOT/'proverka/early_541/validation.csv',dtype={'block':str}).query('k==5').set_index(['branch','block','h'])
for (h,k),z in v[v.branch.eq('full')&v.block.ne('2016')].groupby(['h','k']):
 b=a.loc[[(r.branch,r.block,r.h) for r in z.itertuples()],'model'].to_numpy()
 assert ((z.model<z.control)&(z.model<z.diagonal)&(z.model<b)).sum()<=1
rule='H543_P5';ref='H541_P5'
for period,sign in [('full',-1),('full_bez2022',1),('T2019',-1)]:token(sign*(score.loc[(period,22,rule),'m17']-old.loc[(period,22,ref),'m17']),6)
z=delta.loc[delta.h.eq(22)&delta.rule.eq(rule)]
years=z.loc[z.period.eq('full')&z.axis.eq('year')].set_index('key').dq
token(years.loc['2022'],6);assert years.idxmax()=='2023'
names=z.loc[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key').dq
assert set(names[names<0].index)=={'IRAO','NVTK'} and (names>0).sum()==5 and (names==0).sum()==10
for period in ('full','T2019'):assert score.loc[(period,1,rule),'m17']>old.loc[(period,1,ref),'m17']
assert score.loc[('full',5,rule),'m17']<old.loc[('full',5,ref),'m17'] and score.loc[('T2019',5,rule),'m17']>old.loc[('T2019',5,ref),'m17']
for period in ('full','T2019'):assert score.loc[(period,22,'H543_P22'),'m17']>old.loc[(period,22,ref),'m17']
assert score.loc[('full',22,'H543_P63'),'m17']<old.loc[('full',22,ref),'m17'] and score.loc[('T2019',22,'H543_P63'),'m17']>old.loc[('T2019',22,ref),'m17']
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
g=groups.loc[groups.rule.eq(rule)&groups.h.eq(22)]
for period,counts in [('full',dict(year=6,month=72,ticker=11,state=3)),('T2019',dict(month=6,ticker=5,state=0,shock=0))]:
 for axis,n in counts.items():assert g.loc[g.period.eq(period)&g.axis.eq(axis),'dq'].lt(0).sum()==n
months=g.loc[g.period.eq('full')&g.axis.eq('month')].set_index('key').dq
assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
assert f.fixed==143 and f.new==109 and t.fixed==4 and t.new==19
names=g.loc[g.period.eq('T2019')&g.axis.eq('ticker')].set_index('key').dq
assert names.idxmin()=='PHOR' and names.idxmax()=='MTLR'
assert t.mae<t.mae0 and t.rmse>t.rmse0
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token((t.mae0-t.mae)*1e4,5);token((t.rmse-t.rmse0)*1e4,5)
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_543.csv').set_index(['rule','period','h']).loc[(rule,'full',22)]
token(d0.p2,6);token(d0.p2_hln,6);token(d0.p_boot,4)
c=pd.concat([pd.read_csv(ROOT/'proverka/RESPONSE_CALLS_EARLY_543.csv'),pd.read_csv(ROOT/'proverka/RESPONSE_CALLS_543.csv')])
assert len(c)==9975 and not c.legacy_branch.any() and not c.changed.any()
assert len(c)+2*105==10185 and '10185' in text
print('PASS K546 ANALIZ early decompositions, episodes, comparative effects, shock groups, metrics/D0 and zero-branch control;9975unique schedule calls+210external repeats; no new cuts')
