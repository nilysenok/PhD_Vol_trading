from run690 import *
D=read()
R=rows(D,date(2019,1,1))
for end,c in [(date(2018,1,1),'V'),(date(2017,10,1),'S')]:
 T=[(x,m) for e,x,m in R if e['first']<end and e['channel']==c]
 p=rank([x[:-1] for x,m in T])
 for k in sorted(set.union(*(m for x,m in T))):
  a=[x for x,m in T if k not in m]
  q,r=rank([x[:-1] for x in a]),rank(a)
  if (q,r)!=(p,p+1):print(c,end,k,len(a),q,r)
