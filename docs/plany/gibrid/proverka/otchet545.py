"""Only published K548 analysis from independently verified tables."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
text=(ROOT/'deep_545/ANALIZ.md').read_text().replace('−','-')
score=pd.read_csv(ROOT/'krug_545/REZ.csv').set_index(['period','h','pravilo'])
summary=pd.read_csv(ROOT/'deep_545/SUMMARY.csv').set_index(['rule','period','h'])
groups=pd.read_csv(ROOT/'deep_545/GROUPS.csv',dtype={'key':str})
delta=pd.read_csv(ROOT/'deep_545/DELTA_GROUPS.csv',dtype={'key':str})

def token(x,precision):
 value=f'{x:.{precision}f}'.replace('.',',');assert value in text,(value,precision)

d=pd.read_csv(ROOT/'proverka/early_545/diagnostics.csv');z=d[d.h.eq(22)]
for branch,n in [('full',3910),('T2019',3944)]:
 assert z[z.branch.eq(branch)].groupby('k').changed.sum().eq(n).all()
v=pd.read_csv(ROOT/'proverka/early_545/validation.csv',dtype={'block':str})
old=pd.read_csv(ROOT/'early_544/validation.csv',dtype={'block':str}).query('k==22').set_index(['branch','block','h'])
for branch,year in [('full','2016'),('T2019','2018')]:
 for k in (5,22,63):
  q=v[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(22)&v.k.eq(k)].iloc[0]
  token(q.model,6)
  if k==5:token(q.v0,6);token(q.diagonal,6)
  qq=v[v.branch.eq(branch)&v.block.ne(year)&v.h.eq(22)&v.k.eq(k)]
  baseline=old.loc[[(branch,b,22) for b in qq.block],'model'].to_numpy()
  assert not ((qq.model<qq.control)&(qq.model<qq.v0)&(qq.model<qq.diagonal)&(qq.model<baseline)).any()
p=pd.read_csv(ROOT/'proverka/early_545/decomposition.csv').set_index(['branch','h','rule'])
for rule in ('I','P22'):
 for column in ('market','personal'):token(p.loc[('T2019',22,rule),column],6)
q=v.query('branch=="T2019" and block=="2018" and h==1 and k==22').iloc[0];token(q.diagonal,6);token(q.model,6)
diff=p.loc[('full',22,'P63')]-p.loc[('full',22,'I')];assert diff.total<0 and diff.market<0 and diff.personal>0
rule='H545_P22';z=delta.loc[delta.h.eq(22)&delta.rule.eq(rule)]
for period in ('full','T2019'):token(z[z.period.eq(period)&z.axis.eq('year')].dq.sum(),6)
years=z[z.period.eq('full')&z.axis.eq('year')].set_index('key').dq
token(years.loc['2022'],6);assert years.drop('2022').sum()>0
for period,counts in [('full',dict(year=3,month=39,ticker=8,shock=3,state=3)),('T2019',dict(month=4,ticker=7,state=2))]:
 for axis,n in counts.items():assert z.loc[z.period.eq(period)&z.axis.eq(axis),'dq'].lt(0).sum()==n
q=z[z.period.eq('full')&z.axis.eq('shock')].set_index('key');token(q.loc['rest','dq'],6)
q=z[z.period.eq('T2019')&z.axis.eq('ticker')].set_index('key');token(q.loc['HYDR','dq'],6)
q=z[z.period.eq('T2019')&z.axis.eq('month')].set_index('key');token(q.loc['2019-12','dq'],6)
f=summary.loc[(rule,'full',22)];t=summary.loc[(rule,'T2019',22)]
token(-f.dq,5);token(t.dq,5)
token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
token((t.rmse-t.rmse0)*1e4,3);token((t.mae0-t.mae)*1e4,4)
assert f.fixed==173 and f.new==104 and t.fixed==4 and t.new==20
token(100*(f.lrv/f.lrv0-1),2);token(100*(f['mean']/f.mean0-1),2)
d0=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_545.csv').set_index(['rule','period','h']).loc[(rule,'full',22)]
token(d0.p2,5);token(d0.p2_hln,5);token(d0.p_boot,4)
j=pd.read_csv(ROOT/'deep_545/JOINT.csv').set_index(['k','period','h']);token(j.loc[(22,'T2019',22),'c23'],4)
print('PASS K548 ANALIZ early changes, decomposition, groups to544P22, metrics/D0 and JOINT; no new cuts')
