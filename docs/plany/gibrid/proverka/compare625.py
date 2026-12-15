from base625 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'625.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
cal=load(D/'opened625.csv')
table('dates',cal,load(A/'dates.csv'),k+['s'])
old=load(D/'support625.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local','npairs']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params625.csv')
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
for ours in [load(D/'freeze625.csv'),load(A/'ledger.csv')]:
 z=ours.pivot(index=k,columns='rule',values='sha256')
 for label in 'LJC':
  diff=z[RULES[:7]+[label+r for r in 'IOCMD']].ne(z[label+'R'],axis=0)
  print(label,diff.sum().to_dict(),diff.all(1).sum())
table('loads',load(D/'loads625.csv'),load(A/'loads.csv'),k+['signal','ticker'])
table('scale',load(D/'scale625.csv'),load(A/'scale.csv'),rows+['col'])
prior=P/'early_624'
assert (A/'graph.sha256').read_text().strip()==hashlib.sha256((prior/'graph.csv').read_bytes()).hexdigest()
for a,b in [(D/'freeze624.csv',D/'freeze625.csv'),(prior/'ledger.csv',A/'ledger.csv')]:
 x,y=(load(f).pivot(index=k,columns='rule',values='sha256') for f in (a,b))
 assert x[RULES[:7]].equals(y[RULES[:7]])
 print('378 prior SHA PASS')
for path in ('dates.csv','support.csv','features.csv'):
 assert (A/path).read_bytes()==(prior/path).read_bytes()
for tag in ('params','scale'):
 for a,b in [(D/(tag+'624.csv'),D/(tag+'625.csv')),(prior/(tag+'.csv'),A/(tag+'.csv'))]:
  x=load(a)
  assert x[x.rule.isin(['A','G'])].reset_index(drop=True).equals(load(b))
print('same A G params,scale')
assert not fail,len(fail)
print('PASS')
