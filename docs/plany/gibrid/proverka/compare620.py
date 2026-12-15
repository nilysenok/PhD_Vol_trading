from base620 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(tag+'620.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='gains':a.signal+='R'
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
table('dates',load(D/'opened620.csv').rename(columns={'self':'own','own':'target'}),load(A/'dates.csv'),k+['s'])
old=load(D/'support620.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active','both':'paired','dual':'valid'}),load(A/'support.csv'),k)
p=load(D/'params620.csv').drop(columns='n').rename(columns={'dates':'training_days','grad':'gradient'})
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
s=load(A/'ledger.csv').pivot(index=k,columns='rule',values='sha256')
for label in 'MIR':
 ok=s[RULES[:5]+[label+'K',label+'C']].ne(s[label+'R'],axis=0).all(axis=1)
 assert (ok==(s.index.get_level_values('block')!='2015Q1')).all()
print('distinct all except cold PASS')
assert not fail,len(fail)
print('PASS')
