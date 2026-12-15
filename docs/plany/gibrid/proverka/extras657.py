from compare657 import *
p=load(D/'support657.csv')
s=load(D/'support618.csv').groupby(k[:2])[['active','second']].min().rename(columns={'active':'available','second':'eligible'}).astype(int)
r=fit.copy()
r[['norm2','price','gain']]=0.
r['minimum']=p[['cur1','cur5','cur22']].min(1)
r['passed']=p.active
r=r.join(s,on=k[:2]).fillna(-1)
table('support',r,load(A/'support.csv'),k[:2])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('support/source PASS')
