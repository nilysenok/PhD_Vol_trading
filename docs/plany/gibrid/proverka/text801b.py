from text801 import *
p=e[e.block.str.len()==4]
print('mask',p[['valid_h','weight_h']].abs().max())
for k in ['valid_h','weight_h']:
 print(e.loc[e[k].abs().idxmax()])
for (b,h),z in l[l.block.str.len()==4].groupby(['block','h']):
 z=z.set_index('rule')
 print(b,h)
 for i in 'ACT':
  print(i,[(j,round((z.loss[j]-z.loss[i+'P_X'])*1e6,5)) for j in ('XP',i+'N_X',i+'R_X','JP_X','LP_X')])
  print('B',1e6*(z.loss['B']-z.loss[i+'P_B']))
  r=g[(g.block==int(b))&(g.h==h)].pivot(index=['axis','key'],columns='rule',values='dq')
  r=r.XP-r[i+'P_X']
  print(r.loc['t'].to_dict())
print(e.groupby('signal').adverse.sum())
