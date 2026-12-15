from release784 import *
seal('FREEZE784.txt')
L=load('ledger784.csv');G=load('groups784.csv');E=load('effects784.csv');A=load('params784.csv')
d=load('decision784.csv')
print(d[d.outer==1],d.names.max())
print('rho zeros',len(A[(A.signal=='U')&(A.h0>1e-20)&(A.rho==0)]))
for b in ['2016','2018']:
 l=L[(L.block==b)&L.rule.isin('XP F0 L0 U_C U_R U_P U_S U_Z'.split())].pivot(index='rule',columns='h',values='loss')
 print(b,l.to_string(float_format=lambda x:f'{x:.9f}'))
 print(L[(L.block==b)&(L.h==22)&L.rule.isin(['F0','L0'])][['rule','rmse','mae']].to_string(float_format=lambda x:f'{x:.11f}'))
 print(E[(E.h==22)&(E.block==b)&(E.signal=='U')].to_string(index=False,float_format=lambda x:f'{x:.11g}'))
 print(A[(A.h==22)&(A.block==b)&(A.signal=='U')].to_string(index=False,float_format=lambda x:f'{x:.11g}'))
 for axis in ['month','ticker','t']:
  g=G[(G.h==22)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
  for k,p in [('L0','XP'),('U_R','U_C'),('U_R','U_P')]:
   d=g[p]-g[k];print(k,p,axis,len(d),sum(d>0),sum(d>1e-12),d.max(),d.idxmax(),d.min(),d.idxmin())
