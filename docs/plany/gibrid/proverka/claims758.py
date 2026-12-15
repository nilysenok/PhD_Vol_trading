from pre758 import *
def ext(tag):
 t=load(D/f'{tag}758.csv')
 return t[t.block.isin(['2016','2018'])]
l=ext('ledger');g=ext('groups');e=ext('effects');p=ext('params')
print(l.pivot(index=['block','h'],columns='rule',values='loss')[['XP','OI0','BI0','JI0','L0']].to_string(float_format='%.6f'))
for b,t in l[l.h==22].groupby('block'):
 a=t.set_index('rule')
 print(b, a.loc[['XP','OI0','BI0','JI0'],['rmse','mae']].to_string())
 print(e[(e.block==b)&(e.h==22)&e.rule.isin(['L0','OI0','BI0','JI0'])].to_string(index=False,float_format='%.12f'))
 for k in signals:
  print(k,((a.loss.XP-a.loss[[k+r for r in ['G0','I0','S0','I5']]])*1e6).to_string(float_format='%.7f'))
  slopes=p[(p.block==b)&(p.h==22)&(p.signal==k)&(p.age==0)][list(NAMES)].values
  print(slopes.min(),slopes.max())
  for ax in ['month','ticker']:
   c=g[(g.block==b)&(g.h==22)&(g.axis==ax)].pivot(index='key',columns='rule',values='dq')
   gain=(c.XP-c[k+'I0'])*1.e6
   print(ax,len(gain),sum(gain>1.e-6),gain.loc[[b+'-04'] if ax=='month' else ['AFLT','RTKM']].to_dict())
print(abs(p[p.h==22][list(NAMES)]).to_numpy().max())
print(hashlib.sha256((P/'deep_758/ANALIZ.md').read_bytes()).hexdigest())
