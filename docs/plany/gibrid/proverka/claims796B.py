from release796 import *
seal('FREEZE796.txt')
l=load('ledger796.csv');g=load('groups796.csv')
for b in ['2016','2018']:
 for h in H:
  u=l[(l.block==b)&(l.h==h)].set_index('rule')
  print(b,h,u.loss.O_L,u.loss.A_J-u.loss.C_J,u.loss.X_J-u.loss.C_J)
  for k in ['A_J','C_J','T_J']:
   print(k,'mae rmse',100*(u.mae[k]/u.mae.XP-1),100*(u.rmse[k]/u.rmse.XP-1))
  if h!=22:continue
  for axis in ['ticker','month','t']:
   q=g[(g.block==b)&(g.h==h)&(g.axis==axis)].pivot(index='key',columns='rule',values='dq')
   w=q.XP-q.C_J;print(axis,(w>1.e-12).sum(),len(w),w.to_dict())
   if axis=='ticker':print(w.MTLR+w.LSRG)
