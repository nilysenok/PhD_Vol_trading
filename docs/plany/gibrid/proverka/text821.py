from pre821 import *
def read(name):
 t=load(D/(name+'821.csv'))
 return t[~t.block.str.contains('Q')]
p=read('fit');a=read('ledger');g=read('groups');d=read('days');e=read('effects')
print(a.pivot(index=['block','h'],columns='rule',values='loss')[['XP','L_J','D','A','P','M','R']].T.to_string(float_format=lambda n:f'{n:.5f}'))
for year in ('2016','2018'):
 def sel(t):return t[(t.block==year)&(t.h==22)]
 print(year)
 s=sel(a).set_index('rule')
 print(s.loss.L_J-s.loss,s.loss.D-s.loss.P)
 print(((s.loc['R',['mae','rmse']]/s.loc[['L_J','XP'],['mae','rmse']]-1)*100))
 u=sel(p)
 print(u.groupby('rule').norm.mean().to_dict(),u[(u.rule=='P')&(u.norm==0)].ticker)
 print(u.groupby('rule').change.sum(),u[u.delta>0].groupby('rule').size())
 r=sel(g).pivot(index=['axis','key'],columns='rule',values='dq')
 for name in ['M','R']:
  delta=r.L_J-r[name];print(name,delta.groupby(level=0).agg(['sum','count',lambda f:sum(f>0)]))
  print(delta['t'].to_dict(),delta['ticker']['HYDR'],delta['ticker']['SBER'],sum((r[['L_J','D','A','T0','C_J','XP']].loc['ticker'].min(axis=1)-r[name].loc['ticker'])>1e-12))
 f=sel(d)
 print(f[f.date.isin(['2018-03-09','2018-03-07','2016-03-16'])].to_string(float_format=lambda n:f'{n:.9f}'))
 print(sel(e).to_string(float_format=lambda n:f'{n:.9f}'))
