from release788C import *
seal('FREEZE788.txt')
L=load('ledger788.csv');G=load('groups788.csv');E=load('effects788.csv');A=load('params788.csv')
d=load('decision788.csv')
print(d.to_string(index=False))
for b in ['2016','2018']:
 l=L[(L.block==b)].pivot(index='rule',columns='h',values='loss')
 print(b,l.to_string(float_format=lambda x:f'{x:.10g}'))
 for h in H:
  print(b,h)
  e=E[(E.block==b)&(E.h==h)];a=A[(A.block==b)&(A.h==h)]
  print(e.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  print(a[['rule','sigma','theta']].to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  l=L[(L.block==b)&(L.h==h)].set_index('rule')
  print(l[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
  for k in ['K',*[p+'_'+r for p in 'FPS' for r in 'ODM']]:
   for axis in ['ticker','month','t']:
    g=G[(G.h==h)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
    for p in (['XP'] if k=='K' else ['XP','K']):
     u=(g[p]-g[k])*1e6
     print(k,axis,p,sum(u>1e-6),'top',u.idxmax(),u.max(),'low',u.idxmin(),u.min(),'sum',u.sum())
     if axis=='t':print(u.to_dict())
