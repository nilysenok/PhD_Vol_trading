import pandas as pd
def f(tag):return pd.read_csv(tag+'801.csv',float_precision='round_trip')
l=f('ledger');e=f('effects');g=f('groups')
print(e[['all_h','valid_h','weight_h']].abs().max())
for (b,h),z in l[l.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h,*[round(z.loc[k,'loss'],9) for k in ['XP','AP_X','CP_X','TP_X','JP_X','LP_X']])
 for a in 'ACT':
  q=e[(e.block==b)&(e.h==h)&(e.signal==a)].iloc[0]
  print(a,*[round(q[k],9) for k in ['odd_B','cost_B','odd_X','cost_X','valid_h','weight_h','adverse']])
  w=a+'P_X'
  print(100*(z.loc[w,['mae','rmse']]/z.loc['XP',['mae','rmse']]-1))
  r=g[(g.block==int(b))&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
  r=r.XP-r[w]
  for m in ['ticker','month','t']:
   k=r.loc[m]
   print(m,sum(k>0),len(k),k.idxmin(),k.min(),k.idxmax(),k.max())
