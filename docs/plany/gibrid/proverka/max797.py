from pre797 import *
keys=['branch','block','h','rule','ticker']
a,b=[load(p).set_index(keys) for p in (D/'params797.csv',P/'early_797/params.csv')]
for j in ['grad','norm']:
 y=(a[j]-b[j]).abs();i=y.idxmax();print(j,i,y[i],a[j][i],b[j][i])
print('max grad',a.grad.max(),b.grad.max())
for g in [a,b]:assert g.grad.max()<=1e-11 and not g[g.rows<22].norm.any()
l=load('ledger797.csv')
for b in ['2016','2018']:
 for h in H:
  u=l[(l.block==b)&(l.h==h)].set_index('rule')
  print(b,h,*[f'{u.loss[k]:.6f}' for k in ['XP','Z_Dg','Z_J','M_J','I_J','V_J','F_J','R_J']])
  for k in 'IMV':
   print(k,'XP-J',u.loss.XP-u.loss[k+'_J'],'Dg-J',u.loss[k+'_Dg']-u.loss[k+'_J'],'O-J',u.loss.Z_J-u.loss[k+'_J'])
