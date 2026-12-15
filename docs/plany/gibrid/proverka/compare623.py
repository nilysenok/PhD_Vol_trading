from base623 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(tag+'623.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='gains':a.signal=a.signal.map(lambda t:t+'R' if t!='U' else t)
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
cal=load(D/'opened623.csv').rename(columns={'d':'d0'})
for br,y in (('full',2016),('T2019',2018)):
 d,u=fx(P,y)
 use=cal.branch==br
 for j in [1,2,3]:
  cal.loc[use,'d'+str(j)]=['NaT' if t=='NaT' else str(d[d.searchsorted(np.datetime64(t))-j]) for t in cal.loc[use,'d0']]
table('dates',cal,load(A/'dates.csv'),k+['s'])
old=load(D/'support623.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params623.csv').drop(columns=['n']).rename(columns={'active':'active_days','grad':'gradient'})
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
other=load(P/'early_622/ledger.csv')
for ours,before in [(load(D/'freeze623.csv'),load(D/'freeze622.csv')),(load(A/'ledger.csv'),other)]:
 z=ours.pivot(index=k,columns='rule',values='sha256')
 y=before.pivot(index=k,columns='rule',values='sha256')
 assert y[RULES[:8]].equals(z[RULES[:8]])
 print('all 432 SHA PASS')
 for label in 'TJE':
  diff=z[RULES[:9]+[label+r for r in 'CLK']].ne(z[label+'R'],axis=0)
  print(label,diff.sum().to_dict(),diff.all(1).sum())
table('matrices',load(D/'matrices623.csv'),load(A/'matrices.csv'),rows+['ticker'])
table('envelope',load(D/'envelope623.csv').rename(columns={'p0':'V','p1':'D','p2':'R'}),load(A/'envelope.csv'),k)
table('personal',load(D/'personal623.csv').rename(columns={'numerator':'score'}),load(A/'personal.csv'),rows+['ticker'])
X=load(D/'scale623.csv').rename(columns={'j':'column','sigma':'sd'})
X.column=X.column.map(dict(enumerate('b V D R VL DL RL'.split())))
table('scale',X,load(A/'scale.csv'),k+['column'])
assert not fail,len(fail)
print('PASS')
