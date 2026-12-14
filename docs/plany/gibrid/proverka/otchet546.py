"""K549 published analysis claims only, no new slices."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_546/ANALIZ.md').read_text().replace('−','-')
summary=pd.read_csv(ROOT/'deep_546/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_546/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_546/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

v=pd.read_csv(ROOT/'proverka/early_546/validation.csv',dtype={'block':str})
old=pd.read_csv(ROOT/'proverka/early_545/validation.csv',dtype={'block':str}).query('k==22').set_index(['branch','block','h'])
for branch,year in [('full','2016'),('T2019','2018')]:
 for k in (5,22,63):
  q=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)&v.k.eq(k)].iloc[0]
  token(q.model,6)
  if k==5:token(q.v0,6);token(q.diagonal,6);assert (q.model>q.diagonal)==(branch=='full')
  if k==22:assert q.model<q.diagonal
  assert q.model>q.v0
  qq=v[v.branch.eq(branch)&v.block.ne(year)&v.h.eq(22)&v.k.eq(k)]
  baseline=old.loc[[(branch,b,22) for b in qq.block],'model'].to_numpy()
  assert not ((qq.model<qq.control)&(qq.model<qq.v0)&(qq.model<qq.diagonal)&(qq.model<baseline)).any()
p=pd.read_csv(ROOT/'proverka/early_546/decomposition.csv').set_index(['branch','h','rule'])
for rule in ('I','P63'):
 for column in ('market','personal'):token(p.loc[('T2019',22,rule),column],6)
assert p.loc[('T2019',22,'P63'),'personal']<p.loc[('T2019',22,'I'),'personal'] and p.loc[('T2019',22,'P63'),'market']>p.loc[('T2019',22,'I'),'market']
d=pd.read_csv(ROOT/'proverka/early_546/diagnostics.csv');author=pd.read_csv(ROOT/'early_546/diagnostics.csv')
assert d.active.eq(0).all()
assert d[d.k.eq(5)].groupby('branch').changed.sum().loc[['full','T2019']].tolist()==[12376,12478]
assert (d[d.k.eq(5)].groupby('branch').pg.max()>1).all()
assert (author.loc[author.k.ne(5),'pg']<1e-11).all()
rule='H546_P22';z=delta.loc[delta.h.eq(22)&delta.rule.eq(rule)]
for period,sign in [('full',1),('T2019',-1)]:token(sign*z[z.period.eq(period)&z.axis.eq('year')].dq.sum(),6)
for period,counts in [('full',dict(year=4,month=51,ticker=8)),('T2019',dict(month=9,ticker=13,state=3))]:
 for axis,n in counts.items():assert z.loc[z.period.eq(period)&z.axis.eq(axis),'dq'].lt(0).sum()==n
q=z[z.period.eq('T2019')&z.axis.eq('month')].set_index('key');token(q.loc['2019-12','dq'],6);token(q.loc['2019-07','dq'],6)
q=z[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key');assert q.dq.idxmin()=='HYDR' and q.dq.idxmax()=='RTKM'
q=z[z.period.eq('full')&z.axis.eq('year')].set_index('key');token(q.loc['2022','dq'],6)
q=z[z.period.eq('full')&z.axis.eq('shock')].set_index('key');token(-q.loc['many','dq'],6);token(q.loc['rest','dq'],6)
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
token(f.dq,5);token(t.dq,5)
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token((t.rmse-t.rmse0)*1e4,5);token((t.mae0-t.mae)*1e4,5)
assert f.fixed==180 and f.new==95 and t.fixed==5 and t.new==20
q=groups[groups.rule.eq(rule)&groups.h.eq(22)&groups.period.eq('T2019')&groups.axis.eq('ticker')];assert q.dq.lt(0).sum()==6
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_546.csv').set_index(['rule','period','h']).loc[(rule,'full',22)]
token(d0.p2,5);token(d0.p2_hln,5);token(d0.p_boot,4)
print('PASS K549 ANALIZ controls, order effects, pg/active diagnostics, decomposition, groups to545P22, metrics and D0; no new cuts')
