from score621 import *
k=['branch','block','h']
x=load(D/'params621.csv')
z=load(D/'freeze621.csv')
p=load(D/'freeze618.csv')
assert p[p.rule.isin(RULES[:5])].reset_index(drop=True).equals(z[z.rule.isin(RULES[:5])].reset_index(drop=True))
print('270 B XP T P OR equal')
s=z.pivot(index=k,columns='rule',values='sha256')
for label in 'VDR':
 other=RULES[:7]+[label+r for r in 'UWFL']
 different=s[other].ne(s[label+'R'],axis=0)
 print(label,different.sum().to_dict(),different.all(1).sum())
assert x.grad.max()<1.e-9
print('max grad',x.grad.max())
a=np.cosh(.2)-np.cosh(.18);b=np.cosh(.22)-np.cosh(.2)
print('scenario',a*.1,b*.1,.1*(.6*a-.4*b))
n=load(D/'opened621.csv')
for br,y in (('full',2016),('T2019',2018)):
 d,u=fx(P,y)
 for block,f in n[n.branch==br].groupby('block'):
  o=f[f.h==1]
  assert len(o)*3==len(f)
  for t in o.itertuples():
   s=np.datetime64(t.s)
   eligible=np.flatnonzero((d>=s-10)&(d<=s-2))
   stamp=str(d[eligible[-1]]) if len(eligible) and eligible[-1]>=3 else 'NaT'
   assert stamp==t.d
  for h in H:assert list(f[f.h==h].d)==list(o.d)
  if block==str(y):print(br,y,len(o),sum(o.d!='NaT'),o.d[o.d!='NaT'].nunique())
print('all 4530 calendars recomputed by direct search PASS')
