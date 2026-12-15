from pre746 import *
L,G,E=[load(D/f'{tag}746.csv') for tag in ('ledger','groups','effects')]
for y in ['2016','2018']:
 e=E[(E.block==y)&(E.h==22)].set_index('rule')
 print(y,e[['dates','win','flips']].join(e[['linear','cost','gain','route','logpart']]*1e6).to_string())
 for a in ['month','ticker']:
  t=G[(G.block==y)&(G.h==22)&(G.axis==a)].pivot(index='key',columns='rule',values='dq')
  for r in ['GI','FI','MI']:print(a,r,((t.XP-t[r])>1.e-12).sum(),((t.XP-t[r])< -1.e-12).sum())
 print(L[(L.block==y)&L.h.isin([5,22])&L.rule.isin(['GI','XP'])].drop(columns='sha256').to_string(float_format=lambda t:f'{t:.12f}'))
f=L[L.block=='2015Q1']
for _,q in f.groupby(['branch','h']):
 assert q.iloc[5:].sha256.eq(q.iloc[1].sha256).all()
