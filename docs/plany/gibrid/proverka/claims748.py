from pre748 import *
L,G,E,T=[load(D/f'{tag}748.csv') for tag in ('ledger','groups','effects','paired')]
for (year,h),df in L[~L.block.str.contains('Q')].groupby(['block','h']):
 l=df.set_index('rule')
 print(year,h,'XP',l.loss['XP'],'C vs XP',(l.loss['XP']-l.loss['C'])*1e6)
 for k in marks:
  i=k+'I';z=k+'Z'
  d=(l.loc[['XP','C',z,k+'S',k+'O'],'loss']-l.loss[i])*1e6
  e=E[(E.rule==i)&(E.parent==z)&(E.block==year)&(E.h==h)].iloc[0]
  q=T[(T.signal==k)&(T.block==year)&(T.h==h)].iloc[0]
  print(i,'vs XP,C,Z,S,O',d.round(6).tolist())
  print('step',e.linear*1e6,e.cost*1e6,e.square,e.dates,e.win,e.flips,'local',q.linear*1e6,q.cost*1e6,(q.linear-q.cost)*1e6)
  for a in ['month','ticker']:
   x=G[(G.block==year)&(G.h==h)&(G.axis==a)].pivot(index='key',columns='rule',values='dq')
   print(a,'vs XP Z S O and intersection XP,Z,S',(x[['XP',z,k+'S',k+'O']].sub(x[i],axis=0)>1e-12).sum().tolist(),(x[['XP',z,k+'S']].min(1)-x[i]>1e-12).sum())
for (br,h),t in L[L.block=='2015Q1'].groupby(['branch','h']):
 assert t.iloc[5:].sha256.eq(t.iloc[1].sha256).all()
