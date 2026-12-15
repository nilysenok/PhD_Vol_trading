from pre744 import *
seal('FREEZE744.txt')
x=load(D/'ledger744.csv')
print('max tail',x['tail'].max())
a=x[~x.block.str.contains('Q')]
t=a.pivot(index=['block','signal','h'],columns='rule',values='err')
print(t.to_string(float_format=lambda y:f'{y:.9f}'))
print('U better H',sum(t.U<t.H))
print(a.query('rule=="H" and signal=="G"').drop(columns='sha256').to_string(index=False))
u=load(D/'groups744.csv')
for (b,mark,ax),grp in u[u.h==22].groupby(['block','signal','axis']):
 d=grp.pivot(index='key',columns='rule',values=['err','brier'])
 print(b,mark,ax,len(d),(d.err.H<d.err.W).sum(),((d.brier.H<d.brier.W)&(d.err.H<d.err.W)).sum())
print(a.query('rule=="H" and h==22').flips.tolist())
