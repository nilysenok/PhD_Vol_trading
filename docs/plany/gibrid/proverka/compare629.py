from base629 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'629.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
cal=load(D/'opened629.csv')
table('dates',cal,load(A/'dates.csv'),k+['s'])
old=load(D/'support629.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params629.csv').rename(columns={'N':'active_days','res':'gradient','l0':'d0','l1':'d1','l2':'d2'})
b=load(A/'params.csv')
table('params',p,b,rows)
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
a=load(P/'early_618/ledger.csv')
b=load(A/'ledger.csv')
a=a[a.rule.isin(RULES[:5])]
b=b[b.rule.isin(RULES[:5])]
assert len(a)==len(b)==270 and a.set_index(rows).sort_index().sha256.equals(b.set_index(rows).sort_index().sha256)
print('B XP T P OR equal')
for ours in [load(D/'freeze629.csv'),load(A/'ledger.csv')]:
 z=ours.pivot(index=k,columns='rule',values='sha256')
 for label in 'VJD':
  diff=z[RULES[:5]+[label+r for r in 'CMQ']].ne(z[label+'R'],axis=0)
  print(label,diff.sum().to_dict(),diff.all(1).sum())
prior=P/'early_624'
for a,b in [(D/'freeze624.csv',D/'freeze629.csv'),(prior/'ledger.csv',A/'ledger.csv')]:
 x,y=(load(f).pivot(index=k,columns='rule',values='sha256') for f in (a,b))
 assert x[RULES[:5]].equals(y[RULES[:5]])
 print('270 prior SHA PASS')
def certificates(path,main):
 src=load(path)
 param=(load(A/'params.csv') if main else p).set_index(rows)
 pieces=[]
 past={}
 zeros={}
 for k,g in src.groupby(rows,sort=False):
  key=param.loc[k]
  assert key.active_days>=22 and g['count'].sum()==key.active_days and key.scenarios==len(g)
  assert list(g.scenario)==list(range(len(g)))
  w=list(map(Q,g.weight))
  points=list(zip(map(Q,g.g0),map(Q,g.g1)))
  a=certificate(points,w)
  assert a==hull(points)[0]
  assert all(t==a[0] for t in map(Q,g.a0)) and all(t==a[1] for t in map(Q,g.a1))
  assert all(t==dot(a,a) for t in map(Q,g.squared))
  assert abs(key.norm-math.hypot(*map(float,a)))<=1.e-11
  assert abs(key.step-min(.5,key.norm/(22+4*key.energy)))<1.e-12
  assert max(g.delta)<=-key.step*key.norm+2*key.energy*key.step**2+1.e-9
  if k[3].endswith('Q'):
   t=(k[0],k[2],k[3])
   normed=[(x/Q(int(key.active_days)),y/Q(int(key.active_days))) for x,y in points]
   if t in past:
    prev,prior=past[t]
    assert normed[:-1]==prev
    if prior:assert a==(0,0)
   past[t]=(normed,a==(0,0))
  if a==(0,0):zeros[k[3]]=1+zeros.get(k[3],0)
  pieces.append((k,a==(0,0)))
 assert len(pieces)==576 and len(src)==1512
 print('exact',len(pieces),len(src),zeros)
 out=src.drop(columns=['weight']).copy()
 for name in ['g0','g1','a0','a1','squared']:out[name]=src[name].map(lambda v:float(Q(v)))
 return out
left=certificates(D/'certificates629.csv',False)
right=certificates(A/'certificates.csv',True)
table('certificates',left,right,rows+['scenario'])
for src in p,load(A/'params.csv'):
 cold=src[src.active_days<22]
 assert len(cold)==72 and (cold[['norm','energy','step','t0','t1','scenarios']]==0).all().all()
print('cold records',len(cold))
assert not fail,len(fail)
print('PASS')
