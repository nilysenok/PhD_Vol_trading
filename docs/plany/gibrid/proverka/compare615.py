from base615 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('dates',k+['s']),('params',rows),('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('windows' if tag=='dates' else tag)+'615.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='dates':
  a=a.rename(columns={'middle':'mid'})
 if tag=='params':
  a=a.rename(columns={'pairs':'transitions','last_pair':'last_t','consistency':'continuation'})
  assert (abs(a.set_index(rows).grad-b.set_index(rows).grad)<=1e-11).all()
 if tag=='gains':
  a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support615.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions']).rename(columns={'dates':'training','active':'available','pairs':'transitions'}),load(A/'support.csv'),k)
p=load(D/'params615.csv').merge(old,on=k,suffixes=('','_prior'),validate='many_to_one')
assert len(p)==48*15 and p.dates.eq(p.dates_prior).all() and p.n.eq(p.rows).all() and p.pairs.eq(p.pairs_prior).all()
table('moment',load(D/'diagnostics615.csv').rename(columns={'mean':'avg'}),load(A/'moment.csv'),k+['signal','rule'])
import hashlib
for line in (A/'source.txt').read_text().splitlines()[1:]:
 f,h=line.split()
 assert hashlib.sha256((P/'early_614'/f).read_bytes()).hexdigest()==h
 assert hashlib.sha256((A/f).read_bytes()).hexdigest()==h
 print('identical',f)
a=load(P/'early_614/ledger.csv')
b=load(A/'ledger.csv')
a=a[a.rule.isin(['B','XP','Y','JR'])].replace({'rule':{'JR':'S'}})
b=b[b.rule.isin(['B','XP','Y','S'])]
assert len(a)==len(b)==216 and a.set_index(rows).sort_index().sha256.equals(b.set_index(rows).sort_index().sha256)
print('B XP Y S vs B XP Y JR equal')
assert not fail,len(fail)
print('PASS')
