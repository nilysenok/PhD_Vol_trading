from release776 import *
seal('FREEZE776.txt')
L=load('ledger776.csv');G=load('groups776.csv');E=load('effects776.csv');A=load('params776.csv')
for b in ['2016','2018']:
 l=L[(L.block==b)&L.rule.isin(['XP','M','IM'])].pivot(index='rule',columns='h',values='loss')
 print(b,l.to_string())
 l=L[(L.block==b)&(L.h==22)].set_index('rule')
 for k in ['XP','M','IM','A_F','B_F','C_F','I_F']:print(k,'%.6f %.4f %.4f'%(l.loss[k],l.rmse[k]*1e4,l.mae[k]*1e4))
 print(E[(E.h==22)&(E.block==b)&(E.signal=='A')].to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 print(A[(A.h==22)&(A.block==b)&(A.signal=='A')].to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 for axis in ['month','ticker','t']:
  g=G[(G.h==22)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
  d=g.A_D-g.A_F;print(axis,len(d),sum(d>0),sum(d>1e-12),d.max(),d.idxmax())
