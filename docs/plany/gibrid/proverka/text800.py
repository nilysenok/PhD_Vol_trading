import pandas as pd
def f(tag):return pd.read_csv(tag+'800.csv',float_precision='round_trip')
l=f('ledger');e=f('effects');p=f('params');g=f('groups')
print(p.limited.sum(),p[p.block.str.len()==4].limited.sum(),f('personal').ok.sum())
for (b,h),z in l[l.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],7) for k in ['XP','W_X','U_X','S_X','H_X','D_X','R_X']])
 for a in ('WUS' if h==22 else 'W'):
  q=e[(e.block==b)&(e.h==h)&(e.rule==a+'_X')].iloc[0]
  print(a,z.loc['B','loss']-z.loc[a+'_C','loss'],q.bridge,q.log-q.linear)
 if h==5 or (h==22 and b=='2018'):
  a='U_X' if h==22 else 'W_X'
  print(100*(z.loc[a,['mae','rmse']]/z.loc['XP',['mae','rmse']]-1))
  r=g[(g.block==int(b))&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
  r=r.XP-r[a]
  for m in ['ticker','month','t']:
   q=r.loc[m]
   print(m,sum(q>0),len(q),q[q.index.isin(['MTLR','SBER','2018-04','2018-03'])].to_dict())
