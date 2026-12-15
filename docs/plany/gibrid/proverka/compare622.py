from base622 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(tag+'622.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='gains':a.signal+='R';a=pd.concat([a,load(D/'control622.csv')])
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
cal=load(D/'opened622.csv').rename(columns={'d':'d0'})
for br,y in (('full',2016),('T2019',2018)):
 d,u=fx(P,y)
 use=cal.branch==br
 for j in [1,2,3]:
  cal.loc[use,'d'+str(j)]=['NaT' if t=='NaT' else str(d[d.searchsorted(np.datetime64(t))-j]) for t in cal.loc[use,'d0']]
table('dates',cal,load(A/'dates.csv'),k+['s'])
old=load(D/'support622.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params622.csv').drop(columns=['n']).rename(columns={'active':'active_days','grad':'gradient'})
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
for label in 'VDR':
 ok=s[RULES[:8]+[label+r for r in 'CLK']].ne(s[label+'R'],axis=0).all(axis=1)
 assert (ok==(s.index.get_level_values('block')!='2015Q1')).all()
print('distinct all except cold PASS')
assert (s.VK==s.DK).all()
table('personal',load(D/'personal622.csv').rename(columns={'numerator':'score'}),load(A/'personal.csv'),rows+['ticker'])
X=load(D/'scale622.csv').rename(columns={'j':'column','sigma':'sd'})
X.column=X.column.map(dict(enumerate('b V D R VL DL RL'.split())))
table('scale',X,load(A/'scale.csv'),k+['column'])
assert not fail,len(fail)
print('PASS')
