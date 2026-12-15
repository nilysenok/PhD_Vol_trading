from base626 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal']),('ledger',rows)]:
 a=load(D/(tag+'626.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='gains':a.signal=a.signal.map(lambda t:t+'R' if t in 'LJC' else t)
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support626.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local','npairs']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
p=load(D/'params626.csv')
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
for ours in [load(D/'freeze626.csv'),load(A/'ledger.csv')]:
 z=ours.pivot(index=k,columns='rule',values='sha256')
 for label in 'LJC':
  diff=z[RULES[:5]+[label+r for r in 'CEK']].ne(z[label+'R'],axis=0)
  print(label,diff.sum().to_dict(),diff.all(1).sum())
prior=P/'early_624'
for name,source in (('dates','dates'),('graph','graph'),('original','features')):
 assert (A/(name+'.sha256')).read_text().strip()==hashlib.sha256((prior/(source+'.csv')).read_bytes()).hexdigest()
 print('prior SHA PASS',name)
table('energy',load(D/'energy626.csv'),load(A/'energy.csv'),rows+['s'])
for p in (load(D/'params626.csv'),load(A/'params.csv')):
 q=p[p.active_days>=22]
 v=np.stack([q.total,q.total-q.low,q.total-q.high])
 assert np.array_equal((v.min(0)>1e-10)|(v.max(0)<-1e-10),q.stable.to_numpy())
 assert np.all(q.beta*q.total>=0)
 print('sign checks',len(q),'distance',np.min(abs(abs(v)-1e-10)),'unstable',sum(q.stable==0),'absolute beta',q.beta.abs().max(),'gradient',q.gradient.max())
 print(q.groupby('rule').stable.sum())
assert not fail,len(fail)
print('PASS')
