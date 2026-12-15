from release788C import *
seal('FREEZE788.txt')
L=load('ledger788.csv');G=load('groups788.csv');E=load('effects788.csv');A=load('params788.csv')
d=load('decision788.csv')
print(d[d.outer==1],d.names.max())
for b in ['2016','2018']:
 for h in H:
  l=L[(L.block==b)&(L.h==h)].set_index('rule')
  x=l.loc[[k+'_'+v for k in 'FPS' for v in 'ODM']].loss
  print(b,h,x.idxmin(),'%.6f %.6f %.6f'%(l.loss.XP,l.loss.K,x.min()))
  print(l.loc[['XP','K'],['mae','rmse']].to_string(float_format=lambda y:f'{y:.10f}'))
 print(E[(E.h==22)&(E.block==b)&E.rule.isin(['K','S_M'])].to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 print(x-l.loss.K)
 for axis in ['month','ticker','t']:
  g=G[(G.h==22)&(G.block==b)&(G.axis==axis)].pivot(index='key',columns='rule',values='dq')
  for k,p in [('K','XP'),('S_M','K')]:
   d=g[p]-g[k];print(k,p,axis,len(d),sum(d>0),sum(d>1e-12),d.max(),d.idxmax(),d.min(),d.idxmin())
