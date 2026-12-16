import pandas as pd
def f(tag):return pd.read_csv(tag+'806.csv',float_precision='round_trip',dtype={'block':str})
a=f('ledger');g=f('groups');p=f('params');e=f('effects');d=f('days')
for (b,h),z in a[a.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],9) for k in ['XP']+[j+'R_X' for j in 'AUCILVWT']])
 r=g[(g.block==b)&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=p[(p.block==b)&(p.h==h)].groupby('signal')[['below','inside','above','restricted']].sum()
 print(u.to_string())
 for k in ['AR_X','UR_X','CR_X']:
  print(k,100*(z.loc[k,'mae']/z.loc['XP','mae']-1),100*(z.loc[k,'rmse']/z.loc['XP','rmse']-1))
  D=d[(d.block==b)&(d.h==h)&(d.rule==k[:2])].set_index('date')
  for col in ['xp','own']:
   v=D[col];print('day',col,v.sum(),sum(v>1.e-12),v.idxmin(),v.min(),v.idxmax(),v.max(),v.sum()-v.min(),v.sum()-v.max())
  for ref in ['XP','IR_X','TR_X','WR_X']:
   w=r[ref]-r[k]
   print(ref,z.loss[ref]-z.loss[k])
   for axis in ['ticker','month','t']:
    q=w.loc[axis]
    print(axis,len(q),sum(q>0),q.idxmin(),q.min(),q.idxmax(),q.max())
print(p.groupby('signal')[['below','inside','above','restricted']].sum())
