from release784 import *
seal('FREEZE784.txt')
L=load('ledger784.csv');G=load('groups784.csv');E=load('effects784.csv');A=load('params784.csv')
D1=load('decision784.csv')
print(D1.to_string(index=False))
print(A.groupby('signal').agg({'beta':lambda a:(a>0).sum(),'rho':lambda a:(a>0).sum(),'rhoD':lambda a:(a>0).sum(),'q':lambda a:(a==1).sum()}))
for b in ['2016','2018']:
 for h in H:
  print(b,h)
  e=E[(E.block==b)&(E.h==h)];a=A[(A.block==b)&(A.h==h)]
  print(e.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  print(a.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  l=L[(L.block==b)&(L.h==h)].set_index('rule')
  print(l[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
  for k in 'UVWK':
   for kind in 'RSZ':
    r=k+'_'+kind;p=k+'_C' if kind!='Z' else 'L0'
    for axis in ['ticker','month','t']:
     g=G[(G.h==h)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
     u=(g[p]-g[r])*1e6
     print(r,axis,p,sum(u>1e-6),'top',u.idxmax(),u.max(),'low',u.idxmin(),u.min(),'sum',u.sum())
     if axis=='t':print(u.to_dict())
