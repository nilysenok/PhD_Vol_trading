from pre767 import *
def selected(k):
 t=load(D/f'{k}767.csv')
 return t[(t.h==22)&t.block.isin(['2016','2018'])]
for k in ['params','effects','prob','support']:
 print(selected(k).drop(columns=['sha256'],errors='ignore').to_string(index=False,float_format='%.9f'))
for b,x in selected('ledger').groupby('block'):
 tab=x.set_index('rule')
 g=selected('groups')
 g=g[g.block==b]
 for k in 'LSW':
  v=k+'_V'
  s=tab.loss
  print(b,k,(s.XP-s[k+'_F0'])*1e6,*[(s[k+'_'+j]-s[v])*1e6 for j in ('F0','T','O')],(tab.mae.XP-tab.mae[v])*1e6,(tab.rmse.XP-tab.rmse[v])*1e6)
  for axis,a in g.groupby('axis'):
   p=a.pivot(index='key',columns='rule',values='dq')
   print(axis,*[list((p[j]-p[v])*1e6) if axis=='t' else (p[j]>p[v]).sum() for j in ['XP',k+'_F0']])
