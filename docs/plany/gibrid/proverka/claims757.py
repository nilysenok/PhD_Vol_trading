from pre757 import *
def ext(k):
 t=load(D/f'{k}757.csv')
 return t[t.block.isin(['2016','2018'])]
l=ext('ledger');g=ext('groups');e=ext('effects');p=ext('params')
print(l.pivot(index=['block','h'],columns='rule',values='loss')[['XP','L','Z0','C0','R0']].to_string(float_format='%.6f'))
for (b,h),t in l.groupby(['block','h']):
 a=t.set_index('rule')
 print(b,h,'L gain',1e6*(a.loss.XP-a.loss.L),'C0 advantage vs Z0',1.e6*(a.loss.Z0-a.loss.C0))
 print('gains vs L',((a.loss.L-a.loss[['C0','R0','R5']])*1.e6).to_dict())
 print('vs XP',(a.loc['XP',['loss','rmse','mae']]-a.loc['R0',['loss','rmse','mae']]).to_dict())
 if h!=22:continue
 print(e[(e.block==b)&(e.h==h)&e.rule.isin(['L','R0'])].to_string(index=False,float_format='%.11f'))
 for ax in ['month','ticker']:
  c=g[(g.block==b)&(g.h==h)&(g.axis==ax)&(g.n>0)].pivot(index='key',columns='rule',values='dq')
  gain=(c.L-c.R0)*1.e6
  print(ax,len(gain),sum(gain>1.e-6),gain.idxmin(),gain.min(),gain.idxmax(),gain.max())
print(p.to_string(index=False))
print(hashlib.sha256((P/'deep_757/ANALIZ.md').read_bytes()).hexdigest())
