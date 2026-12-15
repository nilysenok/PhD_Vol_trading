from pre749B import *
L,G,E,A=[load(D/f'{tag}749B.csv') for tag in ('ledger','groups','effects','params')]
for (year,h),df in L[~L.block.str.contains('Q')].groupby(['block','h']):
 l=df.set_index('rule')
 print(year,h,'XP',l.loss['XP'])
 for k in marks:
  i=k+'I'
  d=(l.loc[['XP',k+'S',k+'O',k+'N'],'loss']-l.loss[i])
  e=E[(E.rule==i)&(E.block==year)&(E.h==h)].iloc[0]
  print(i,'vs XP,S,O,N',d.round(9).tolist(),'QLIKE',l.loss[i],'rmse mae micro',1e6*(l.rmse[i]-l.rmse['XP']),1e6*(l.mae[i]-l.mae['XP']))
  print('step',e.linear,e.cost,e.square,e.dates,e.win,e.flips,e.dlinear,e.dcost,int(A[(A.block==year)&(A.h==h)&(A.signal==k)].cap.iloc[0]))
  for a in ['month','ticker']:
   x=G[(G.block==year)&(G.h==h)&(G.axis==a)].pivot(index='key',columns='rule',values='dq')
   print(a,'vs XP S and intersection XP,S',(x[['XP',k+'S']].sub(x[i],axis=0)>1e-12).sum().tolist(),(x[['XP',k+'S']].min(1)-x[i]>1e-12).sum())
for (br,h),t in L[L.block=='2015Q1'].groupby(['branch','h']):
 assert t.iloc[5:].sha256.eq(t.iloc[1].sha256).all()
