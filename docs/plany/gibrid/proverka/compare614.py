from base614 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'614.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a=a.rename(columns={'middle':'mid'})
 if tag=='params':
  a=a.rename(columns={'pairs':'transitions','last_pair':'last_t','consistency':'continuation'})
  for x in a,b:x['continuation']=pd.to_numeric(x.continuation,errors='raise')
  assert a.continuation.notna().sum()==b.continuation.notna().sum()==216
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support614.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions']).rename(columns={'dates':'training','active':'available','pairs':'transitions'}),load(A/'support.csv'),k)
p=load(D/'params614.csv').merge(old,on=k,suffixes=('','_prior'),validate='many_to_one')
assert len(p)==48*16 and p.dates.eq(p.dates_prior).all() and p.n.eq(p.rows).all() and p.pairs.eq(p.pairs_prior).all()
assert not fail,len(fail)
print('PASS')
