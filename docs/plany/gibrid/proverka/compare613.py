from base613 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'613.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a=a.rename(columns={'middle':'mid'})
 if tag=='params':
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
a=load(D/'budget613.csv')
b=load(A/'budget.csv')
table('budget',a,b,rows)
for t in a,b:
 mx=t.deviation.max()
 print('budget max',mx,'G max',t.loc[t.rule.str.endswith('G'),'deviation'].max())
 assert mx<=1e-10
old=load(D/'support613.csv')
assert len(old)==48
table('support',old.rename(columns={'dates':'training','active':'available'}).drop(columns=['rows','positives']),load(A/'support.csv'),k)
p=load(D/'params613.csv').merge(old,on=k,suffixes=('','_prior'),validate='many_to_one')
assert len(p)==48*18 and p.dates.eq(p.dates_prior).all() and p.n.eq(p.rows).all()
assert not fail,len(fail)
print('PASS')
