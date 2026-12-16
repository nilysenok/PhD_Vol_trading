import pandas as pd
def f(tag):return pd.read_csv(tag+'805.csv',float_precision='round_trip',dtype={'block':str})
a=f('ledger');g=f('groups');p=f('params');e=f('effects')
for (b,h),z in a[a.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],9) for k in ['XP','HR_X','LR_X','UR_X','IR_X','VR_X','OR_X','HF_X','HD_X','B','HR_B']])
 r=g[(g.block==b)&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=p[(p.block==b)&(p.h==h)].groupby('signal')[['below','inside','above','restricted']].sum()
 print(u.to_string())
 print(e[(e.block==b)&(e.h==h)&(e.rule.str.startswith('H'))].to_string(index=False))
 for k in ['HR_X','LR_X','UR_X']:
  print(k,100*(z.loc[k,'mae']/z.loc['XP','mae']-1),100*(z.loc[k,'rmse']/z.loc['XP','rmse']-1))
  w=r.XP-r[k]
  for axis in ['ticker','month','t']:
   q=w.loc[axis]
   print(axis,len(q),sum(q>0),q.idxmin(),q.min(),q.idxmax(),q.max())
 print('names',r.loc['ticker'][['XP','HR_X','IR_X','VR_X','OR_X']].to_string())
print(p.groupby('signal')[['below','inside','above','restricted']].sum())
