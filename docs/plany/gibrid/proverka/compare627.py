from base627 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'627.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
cal=load(D/'opened627.csv')
table('dates',cal,load(A/'dates.csv'),k+['s'])
old=load(D/'support627.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params627.csv').rename(columns={'N':'active_days','res':'gradient','l0':'d0','l1':'d1','l2':'d2'})
b=load(A/'params.csv')
assert p.gradient.max()<=1.e-9 and b.gradient.max()<=1.e-9
table('params',p,b,rows)
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
a=load(P/'early_618/ledger.csv')
b=load(A/'ledger.csv')
a=a[a.rule.isin(RULES[:5])]
b=b[b.rule.isin(RULES[:5])]
assert len(a)==len(b)==270 and a.set_index(rows).sort_index().sha256.equals(b.set_index(rows).sort_index().sha256)
print('B XP T P OR equal')
for ours in [load(D/'freeze627.csv'),load(A/'ledger.csv')]:
 z=ours.pivot(index=k,columns='rule',values='sha256')
 for label in 'VJD':
  diff=z[RULES[:5]+[label+r for r in 'MC']].ne(z[label+'R'],axis=0)
  print(label,diff.sum().to_dict(),diff.all(1).sum())
prior=P/'early_624'
for a,b in [(D/'freeze624.csv',D/'freeze627.csv'),(prior/'ledger.csv',A/'ledger.csv')]:
 x,y=(load(f).pivot(index=k,columns='rule',values='sha256') for f in (a,b))
 assert x[RULES[:5]].equals(y[RULES[:5]])
 print('270 prior SHA PASS')
def certificates(path,main):
 recs=[]
 for z in pd.read_csv(path,dtype=str,keep_default_na=False).to_dict('records'):
  k={key:z[key] for key in rows}
  points=[];weights=[]
  for j in range(3):
   weights.append(Q(z['w'+str(j)]))
   points.append(tuple(Q(z['g'+str(j)+str(i) if main else t+str(j)]) for i,t in enumerate('xy')))
  a=certificate(points,weights)
  assert sum(t*t for t in a)==Q(z['squared'])
  if main:assert a==tuple(Q(z[t]) for t in ['a0','a1'])
  assert hull(points)[0]==a
  recs.append(dict(**k,**{'v'+str(i):float(q) for i,q in enumerate([v for p in points for v in p]+list(a)+[Q(z['squared'])])},zero=a==(0,0)))
 assert len(recs)==324
 return pd.DataFrame(recs)
c=certificates(D/'certificates627.csv',False)
d=certificates(A/'certificates.csv',True)
table('certificates',c,d,rows)
print('exact zero count',c.zero.sum(),d.zero.sum())
print('cold records',sum(p.active_days<22))
assert not fail,len(fail)
print('PASS')
