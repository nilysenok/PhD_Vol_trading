from run711 import D,load
def read(n):return load(D/(n+'752.csv'))
def ext(z):return z[z.block.isin(['2016','2018'])&z.h.eq(22)]
d=read('decision')
assert d.passed.sum()==1
print(d[d.signal.eq('WJ')].to_string(index=False))
z=read('cross')
print(z.sum(numeric_only=True))
i=ext(read('interaction'))
print(i[i.signal.eq('WJ')].to_string(index=False,float_format=lambda x:f'{x*1.e6:.8f}'))
l=ext(read('ledger'))
for b in ['2016','2018']:
 v=l[l.block==b].set_index('rule')
 q=v.loc[[r for r in v.index if r.startswith('OWJ')]]
 print(b,(v.loss.XP-q.loss)*1.e6)
 print('B/D',(v.loss.XP-v.loss.OWJB)/(v.loss.XP-v.loss.OWJD))
 print('direct',v.loc[['XP','RD0','RM0','OD0','OM0'],'loss'].to_string(float_format='%.10f'))
 print('MAE/RMSE',q.loc[['OWJB','OWJD'],['mae','rmse']].to_string(float_format='%.12f'))
 e=ext(read('effects'))
 print(e[(e.block==b)&e.rule.isin(['OWJD','OWJM'])].to_string(index=False,float_format=lambda x:f'{x*1.e6:.8f}'))
 g=ext(read('groups'))
 g=g[g.block==b].pivot(index=['axis','key'],columns='rule',values='dq')
 for r in ['OWJD','OWJM']:
  u=(g.OWJB-g[r])*1.e6
  for k in ['ticker','month','t']:
   sub=u.loc[k]
   print(r,k,len(sub),sum(sub>1.e-6),sum(sub))
   assert abs(sum(sub)-(v.loss.OWJB-v.loss[r])*1.e6)<1.e-7
