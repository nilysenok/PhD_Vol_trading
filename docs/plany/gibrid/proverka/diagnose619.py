from score619 import *
k=['branch','block','h']
x=load(D/'params619.csv')
z=load(D/'freeze619.csv')
p=load(D/'freeze618.csv')
assert p[p.rule.isin(RULES[:5])].reset_index(drop=True).equals(z[z.rule.isin(RULES[:5])].reset_index(drop=True))
print('270 B XP T P OR equal')
s=z.pivot(index=k,columns='rule',values='sha256')
for label in 'QNS':
 other=RULES[:6]+[label+'K',label+'C']
 different=s[other].ne(s[label+'R'],axis=0)
 print(label,different.sum().to_dict(),different.all(1).sum())
assert x.grad.max()<1.e-9
print('max grad',x.grad.max())
print('scenario',np.cosh(.1)-np.cosh(.08),np.cosh(.12)-np.cosh(.1),(3*np.cosh(.1)-2*np.cosh(.08)-np.cosh(.12))/6)
n=load(D/'opened619.csv').set_index(k+['ticker'])
for br,y in (('full',2016),('T2019',2018)):
 raw=read(y)
 for b in blocks(y)[1:]:
  ax=axis(raw[raw.date.between(b.start_time,b.end_time)])
  days=np.unique(np.concatenate([d for d,_ in ax]))
  for h in H:
   for name,(ds,v) in zip(NAMES,ax):
    rem=0
    for a,d in enumerate(ds):
     end=days.searchsorted(ds[a+h]) if a+h<len(ds) else len(days)-1
     rem+=end-days.searchsorted(d)
    assert n.loc[(br,str(b),h,name),'opened']==rem
print('918 counts by query residence on calendar PASS')
