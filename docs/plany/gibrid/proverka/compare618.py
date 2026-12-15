from base618 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('maturity',k+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(('history' if tag=='maturity' else tag)+'618.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='gains':a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support618.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible'}),load(A/'support.csv'),k)
p=load(D/'params618.csv')
t=p.merge(old,on=k,suffixes=('','_prior'),validate='one_to_one')
assert len(t)==48 and t.dates.eq(t.dates_prior).all() and t.n.eq(t.rows).all() and t.pairs.eq(t.pairs_prior).all()
w=load(D/'weights618.csv')
wt=w.drop(columns='change12').rename(columns={'lo':'low','hi':'high','change':'changes'})
table('weights',wt,load(A/'weights.csv'),rows+['ticker'])
assert (A/'source.txt').read_bytes()==(P/'early_616/storage.txt').read_bytes()
a=load(P/'early_616/ledger.csv')
b=load(A/'ledger.csv')
a=a[a.rule.isin(RULES[:3])]
b=b[b.rule.isin(RULES[:3])]
assert len(a)==len(b)==162 and a.set_index(rows).sort_index().sha256.equals(b.set_index(rows).sort_index().sha256)
print('B XP T equal')
s=load(A/'ledger.csv').pivot(index=k,columns='rule',values='sha256')
for label in 'ORH':
 assert s[RULES[:5]+[label+'K',label+'C']].ne(s[label+'R'],axis=0).all().all()
print('distinct all PASS')
assert not fail,len(fail)
print('PASS')
