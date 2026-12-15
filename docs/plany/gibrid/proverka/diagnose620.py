from score620 import *
k=['branch','block','h']
x=load(D/'params620.csv')
z=load(D/'freeze620.csv')
p=load(D/'freeze618.csv')
assert p[p.rule.isin(RULES[:5])].reset_index(drop=True).equals(z[z.rule.isin(RULES[:5])].reset_index(drop=True))
print('270 B XP T P OR equal')
s=z.pivot(index=k,columns='rule',values='sha256')
for label in 'MIR':
 other=RULES[:5]+[label+'K',label+'C']
 different=s[other].ne(s[label+'R'],axis=0)
 print(label,different.sum().to_dict(),different.all(1).sum())
assert x.grad.max()<1.e-9
print('max grad',x.grad.max())
a=np.cosh(.2)-np.cosh(.18);b=np.cosh(.22)-np.cosh(.2)
print('scenario',a,b,.5*(.6*a-.4*b))
n=load(D/'opened620.csv')
for br,y in (('full',2016),('T2019',2018)):
 raw=read(y)
 ax=axis(raw[raw.date.dt.year>=2015])
 days=np.unique(np.concatenate([d for d,v in ax]))
 R=[{} for _ in NAMES]
 for i,(ds,v) in enumerate(ax):
  for j,d in enumerate(ds):R[i][d]={g:ds[j+g] for g in H if j+g<len(ds) and v[j+g]>0}
 for h in H:
  q=n[(n.branch==br)&(n.h==h)]
  gs=[g for g in H if g!=h]
  events1=[];events2=[]
  for j in days:
   matches=[]
   for g in gs+[h]:
    vals={u.get(j,{}).get(g) for u in R}
    matches.append(next(iter(vals)) if len(vals)==1 else None)
   if None not in matches[:2]:events1.append((j,*matches[:2]))
   if matches[2] is not None:events2.append((j,matches[2]))
  i=m=0
  for s,r in zip(days,q.itertuples()):
   while i<len(events1) and events1[i][-1]<s:i+=1
   while m<len(events2) and events2[m][-1]<s:m+=1
   t=list(events1[i-1]) if i else ['NaT']*3
   t+=list(events1[i-2][::2]) if i>=2 else ['NaT']*2
   t+=list(events2[m-1]) if m else ['NaT']*2
   assert list(map(str,[s]+t))==[r.s,r.j,r.v1,r.v2,r.prev,r.last,r.self,r.own]
print('all 4530 calendars recomputed by direct search PASS')
