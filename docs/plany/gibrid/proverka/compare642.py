from base642 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('probability',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'642.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
s=load(D/'support642.csv').rename(columns={'lowest':'pairs','n0':'v0','n1':'v1','n2':'vu'})
table('support',s,load(A/'support.csv'),k+['signal'])
cal=load(D/'opened642.csv')
names=['pairs','seen']+['count'+str(i) for i in range(6)]+['age'+str(i) for i in range(6)]
cal=cal.rename(columns={'x'+str(i):col for i,col in enumerate(names)})
assert (cal.u<cal.s).all()
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
p=load(D/'params642.csv').rename(columns={'n2':'nu','mu2':'muu','pi2':'piu','low':'lo','high':'hi'})
# If each daily grid is full for one name, the maximum pair count equals the union count.
qry=cal.groupby(['branch','block']).s.nunique().to_dict()
for (branch,h),q in p.groupby(['branch','h']):
 n=0
 for blk,m in q.groupby('block',sort=False):
  vals=(m.n0+m.n1+m.nu)
  assert vals.max()==n
  assert (m.active==((n>=22)&(vals>0))).all()
  p.loc[m.index,'days']=n
  if 'Q' in blk:
   assert (s.loc[(s.branch==branch)&(s.h==h)&(s.block==blk),'training_days']==n).all()
   n+=qry[branch,blk]-h
p.days=p.days.astype(int)
table('params',p.drop(columns='active'),load(A/'params.csv'),rows+['ticker'])
print('active',sum(s.active),'probabilities',len(p))
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
