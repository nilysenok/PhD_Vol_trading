import pandas as pd
def f(tag):return pd.read_csv(tag+'816.csv',float_precision='round_trip',dtype={'block':str})
a=f('ledger');g=f('groups');p=f('params');e=f('effects');d=f('days');c=f('switches')
print(p.grad.max(),p.norm.max())
print(f('decision').to_string(index=False))
for (b,h),z in a[a.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],9) for k in ['XP','A','O','R','T0','U_J','P_J','M_J','ZU_J','ZP_J','ZM_J']])
 r=g[(g.block==b)&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
 for k in ['U_J','P_J','M_J','ZU_J','ZP_J','ZM_J']:
  print(k,100*(z.loc[k,'mae']/z.loc['XP','mae']-1),100*(z.loc[k,'rmse']/z.loc['XP','rmse']-1))
  D=d[(d.block==b)&(d.h==h)&(d.rule==k)].set_index('date')
  for col in ['xp','own']:
   v=D[col];print('day',col,v.sum(),sum(v>1.e-12),v.idxmin(),v.min(),v.idxmax(),v.max(),v.sum()-v.min(),v.sum()-v.max())
  for ref in ['XP',k[:-3]+dict(U='O',M='R',P='T0')[k[-3]],k[:-1]+'G',k[:-1]+'Dg',k[:-1]+'C']:
   w=r[ref]-r[k]
   print(ref,z.loss[ref]-z.loss[k])
   for axis in ['ticker','month','t']:
    q=w.loc[axis]
    print(axis,len(q),sum(q>0),q.idxmin(),q.min(),q.idxmax(),q.max())
 print(e[(e.block==b)&(e.h==h)&(e.rule.isin(['U_J','P_J','M_J']))].to_string(index=False,float_format='%.9f'))
 print(c[(c.block==b)&(c.h==h)].to_string(index=False,float_format='%.9f'))
