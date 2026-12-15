from release776 import *
seal('FREEZE776.txt')
L=load('ledger776.csv');G=load('groups776.csv');E=load('effects776.csv');A=load('params776.csv')
print(load('decision776.csv').to_string(index=False))
for b in ['2016','2018']:
 e=E[(E.block==b)&(E.h==22)]
 print(e.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 print(A[(A.block==b)&(A.h==22)].to_string(index=False,float_format=lambda x:f'{x:.8g}'))
 l=L[(L.block==b)&(L.h==22)].set_index('rule')
 print(l[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
 for k in 'ABCI':
  r=k+'_F'
  print(b,k,'gain e6',[(p,round((l.loss[p]-l.loss[r])*1e6,8)) for p in ['XP','IM' if k=='I' else 'M',*[k+'_'+v for v in ['D','Q','P','N0']],'B_F']])
  for axis in ['ticker','month','t']:
   g=G[(G.h==22)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
   u=(g[k+'_D']-g[r])*1e6
   print(axis,sum(u>1e-6),'top',u.idxmax(),u.max(),'low',u.idxmin(),u.min(),'sum',u.sum())
