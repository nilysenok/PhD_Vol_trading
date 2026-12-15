from release794 import *
seal('FREEZE794.txt')
l=load('ledger794.csv')
for b in ['2016','2018']:
 for h in H:
  u=l[(l.block==b)&(l.h==h)].set_index('rule')
  print(b,h,*[f'{u.loss[k]:.6f}' for k in ['U','N','L','R','XP','S','O','P_F']])
  a=u.loc[list('LFR')]
  assert a.loss.min()>u.loss.U and a.loss.idxmin()=='R' and a.loss.max()<u.loss.XP and a.rmse.max()<u.rmse.XP
  print('MAE higher',list(a.index[a.mae>u.mae.XP]))
  print('N-L N-F L-R',u.loss.N-u.loss.L,u.loss.N-u.loss.F,u.loss.L-u.loss.R)
