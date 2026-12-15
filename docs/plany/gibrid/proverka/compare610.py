from base610 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'610.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a.loc[a.n<22,['first','last']]='NaT';a.loc[a.n<22,'blocks']=0
  a=a.rename(columns={'day':'s'}).drop(columns='n')
 if tag=='params':
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
  # Last s of any block has no target on any h>=1 within the block.
  print('nonpositive maximum over nonempty dates')
  print(a[a.best_s<0][ids+['best_s']].to_string())
  assert (a.best_s<0).sum()==6
  a.best_s=np.maximum(a.best_s,0)
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
assert not fail,len(fail)
print('PASS')
