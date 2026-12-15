from run727 import *
frozen('FREEZE727.txt')
s=load(D/'sums727.csv')
p=load(D/'path727.csv')
a=load(D/'end727.csv')
print(Q,q,log(300))
for (br,law),m in s.groupby(['branch','law']):
 x=m[m.axis=='all'].groupby(['ticker','h']).log.sum()
 assert len(x)==51
 for axis in ['month','t']:
  np.testing.assert_allclose(m[m.axis==axis].groupby(['ticker','h']).log.sum(),x,atol=1.e-10,rtol=0.)
 end=a[(a.branch==br)&(a.law==law)&(a.h==0)].iloc[0]
 weights=np.exp(x-logsumexp(x))
 print(br,law,x.idxmax(),x.max(),weights.max(),weights.groupby('ticker').sum().max(),(x>0).sum(),len(p[(p.h==0)&(p.law==law)&(p.branch==br)]))
 np.testing.assert_allclose([logsumexp(x)-log(51),weights.max()],[end.log,end.share],rtol=0,atol=1e-10)
 print('t',m[m.axis=='t'].groupby('key').log.sum().to_dict())
print(a[a.law.isin(list('ELM'))].to_string(index=False))
print('PASS')
