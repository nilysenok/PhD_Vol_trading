from base611 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'611.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a.loc[a.n<22,['first','last']]='NaT';a.loc[a.n<22,'blocks']=0
  a=a.rename(columns={'day':'s'}).drop(columns='n')
 if tag=='params':
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
a=load(D/'limits611.csv').rename(columns={'maximum':'deviation'})
b=load(A/'budget.csv')
table('budget',a,b,rows)
for t in a,b:
 mx=t.loc[~t.rule.str.endswith('G'),'deviation'].max()
 print('budget max',mx,'G max',t.loc[t.rule.str.endswith('G'),'deviation'].max())
 assert mx<=1e-10
assert not fail,len(fail)
print('PASS')
