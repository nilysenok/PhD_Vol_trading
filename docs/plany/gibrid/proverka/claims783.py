from release783 import *
seal('FREEZE783.txt')
L=load('ledger783.csv');G=load('groups783.csv');E=load('effects783.csv');A=load('params783.csv')
print(load('decision783.csv').to_string(index=False))
for b in ['2016','2018']:
 for h in H:
  print(b,h)
  e=E[(E.block==b)&(E.h==h)];a=A[(A.block==b)&(A.h==h)]
  print(e.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  print(a.groupby(['signal','kind']).theta.first().to_string(float_format=lambda x:f'{x:.12g}'))
  l=L[(L.block==b)&(L.h==h)].set_index('rule')
  print(l[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
  for k in 'UVWK':
   r=k+'_F'
   print(b,h,k,'gain e6',[(p,round((l.loss[p]-l.loss[r])*1e6,8)) for p in ['XP','F0',*[k+'_'+v for v in ['D','P','N']],'U_F','V_F','K_F']])
   for axis in ['ticker','month','t']:
    g=G[(G.h==h)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
    for p in ['XP','F0',k+'_D']:
     u=(g[p]-g[r])*1e6
     print(axis,p,sum(u>1e-6),'top',u.idxmax(),u.max(),'low',u.idxmin(),u.min(),'sum',u.sum())
     if axis=='t':print(u.to_dict())
