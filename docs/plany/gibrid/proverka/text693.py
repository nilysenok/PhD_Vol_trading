from score693 import *
from hashlib import sha256
text=(P/'deep_693/ANALIZ.md').read_bytes()
print(sha256(text).hexdigest())
for prefix in [False,True]:
 def read(tag):return load(P/'early_693'/(tag+'.csv') if prefix else D/(tag+'693.csv'))
 d=read('ledger')
 z=d[~d.block.str.contains('Q')].pivot(index=['block','h'],columns='rule',values='loss')
 a=read('gains')
 a=a[~a.block.str.contains('Q')&(a.h==22)]
 assert a.logpart.abs().max()<1.e-9
 v=a[a.signal=='VR']
 for k in ('VR','AR'):
  t=a[a.signal==k]
  assert (t.best_v>t.gain).all()
 print('J vs S',list((z.SR-z.J)*1.e6),'VR cost',list(v.cost*1.e6))
 assert (z.K>z.VR).all() and (z.SR>z.J).all()
 eq=np.testing.assert_array_equal
 eq(((z.K-z.VR).iloc[[2,5]]*1.e6).round(),[810,969])
 eq(((z.SR-z.J).iloc[[2,5]]*1.e6).round(),[906,1023])
 eq((v.cost*1.e6).round(),[-3800,-4093])
 for k,x in [('V',[-2.94,-3.04]),('A',[-.24,-.16])]:
  eq(((z[k+'L']-z[k+'R']).iloc[[2,5]]*1.e6).round(2),x)
assert '906 и 1023' in text.decode() and '−3800 и −4093' in text.decode()
print('PASS')
