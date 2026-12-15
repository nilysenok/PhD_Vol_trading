from run711 import D,load
d=load(D/'decision754.csv')
print('passed',d.passed.sum())
print(d[(d.h==22)&(d.rule=='E')])
l=load(D/'ledger754.csv')
x=l[l.block.isin(['2016','2018'])]
z=x.groupby(['block','h','rule'])[['brier','positive','negative','err']].sum()
print(z.to_string(float_format='%.6f'))
print(x[(x.h==22)&(x.phase=='P')&(x.block=='2018')][['rule','brier','flips']])
g=load(D/'groups754.csv')
for (b,phase,ax),t in g[g.h==22].groupby(['block','phase','axis']):
 s=t.pivot(index='key',columns='rule',values='brier')
 print(b,phase,ax,'H-U better/worse',sum(s.U-s.H>1.e-12),sum(s.H-s.U>1.e-12))
 if ax=='month' and b=='2018' and phase=='P':print(s.H-s.U)
 if b=='2018' and ax=='ticker':
  for k in ['brier','err']:
   s=t.pivot(index='key',columns='rule',values=k)
   print('E',k,(s[['A','W']].min(1)-s.E>1.e-12).sum())
