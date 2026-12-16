import pandas as pd
def f(tag):return pd.read_csv(tag+'809.csv',float_precision='round_trip',dtype={'block':str})
a=f('ledger');g=f('groups');p=f('params');e=f('effects');d=f('days');c=f('contrasts')
print(p.grad.max(),p.norm.max())
for (b,h),z in a[a.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],9) for k in ['XP']+[j+'_J' for j in 'OARSHMD']])
 r=g[(g.block==b)&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
 for k in ['A_J','R_J','S_J']:
  print(k,100*(z.loc[k,'mae']/z.loc['XP','mae']-1),100*(z.loc[k,'rmse']/z.loc['XP','rmse']-1))
  D=d[(d.block==b)&(d.h==h)&(d.rule==k)].set_index('date')
  for col in ['xp','own']:
   v=D[col];print('day',col,v.sum(),sum(v>1.e-12),v.idxmin(),v.min(),v.idxmax(),v.max(),v.sum()-v.min(),v.sum()-v.max())
  for ref in ['XP','O_J' if k=='A_J' else 'A_J',dict(A='H',R='M',S='D')[k[0]]+'_J',k[0]+'_Dg']:
   w=r[ref]-r[k]
   print(ref,z.loss[ref]-z.loss[k])
   for axis in ['ticker','month','t']:
    q=w.loc[axis]
    print(axis,len(q),sum(q>0),q.idxmin(),q.min(),q.idxmax(),q.max())
 print(e[(e.block==b)&(e.h==h)&(e.rule.isin(['A_J','S_J','R_J']))].to_string(index=False,float_format='%.9f'))
 print(c[(c.block==b)&(c.h==h)].to_string(index=False,float_format='%.9f'))
