from score617 import *
k=['branch','block','h']
x=load(D/'weights617.csv').set_index(k)
old=load(D/'weights616.csv').set_index(k)
assert x[old.columns].equals(old)
for name in ['history','support','params','features','pairs','windows']:
 assert (D/(name+'617.csv')).read_bytes()==(D/(name+'616.csv')).read_bytes()
print('prior archive equality PASS')
p=load(D/'pen617.csv').set_index(k)
assert ((p['rows']>=p['private']) & (p['shared']<=p['rows']) & (p['shared']+p['private']>=p['rows'])).all()
assert (p['private']<=p.dates).all() and (p.dates<=p['rows']).all()
assert (p.loc[:,['Cm','Ci','Lm','Li','Dm','Di']]>=0).all().all()
for label in 'CLD':
 for idx,col in enumerate('mi'):
  act=x['dates']>=22
  assert (x[label+'R'+col]<=x['F'+col]).all()
  for a,sign in [('R',col),('K','im'[idx])]:
   t=(x['q'+str(idx+1)]-p[label+sign])/x.A
   np.testing.assert_allclose(x[label+a+col],act/(1+np.exp(-t)),rtol=1.e-13)
print('direct and exchanged weights PASS')
for path in [D/'freeze617.csv',P/'early_617/ledger.csv']:
 a=load(path).pivot(index=k,columns='rule',values='sha256')
 for r in 'CLD':
  ctrl=RULES[:8]+[r+'K']
  ok=a[ctrl].ne(a[r+'R'],axis=0).all(axis=1)
  print(path.name,r,'distinct',sum(ok),a.index[~ok].to_list())
  assert ok.equals(x.reindex(a.index)['dates']>=22)
a=np.cosh(.05)-1
print('scenario',a,.25*a)
assert round(a,5)==.00125 and round(.25*a,5)==.00031
