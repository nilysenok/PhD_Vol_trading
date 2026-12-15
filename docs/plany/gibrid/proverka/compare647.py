from base647 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows),('decomposition',k+['signal'])]:
 a=load(D/(tag+'647.csv'))
 b=load(A/(tag+'.csv'))
 if tag in ('ledger','probability'):b=b.drop(columns='sha256')
 table(tag,a,b,ids)
counts=load(D/'counts647.csv')
table('counts',counts,load(A/'counts.csv'),rows+['ticker'])
s=load(D/'support618.csv').drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible'})
s=s.merge(load(D/'support647.csv').rename(columns={'current':'personal',**{'diff'+r:'different'+r for r in 'LEGUC'}}),on=k)
table('support',s,load(A/'support.csv'),k+['signal'])
cal=load(D/'opened647.csv').drop(columns=['ticker']).drop_duplicates()
assert (cal.d<cal.s).all()
table('dates',cal,load(A/'dates.csv'),['branch','block','s'])
p=load(D/'params647.csv').rename(columns={'ready':'observed','center0':'center','center1':'center2','scale0':'scale','scale1':'size','theta0':'theta','theta1':'gamma','capped0':'capped','capped1':'capped2','kkt0':'kkt','kkt1':'kkt2'})
p.n=p.n*p.varying
for r,field in [('G','center'),('E','center2')]:
 ids=p.rule.str.endswith(r)
 sub=p.loc[ids,rows+['ticker']].copy()
 sub.rule=sub.rule.str[0]+'R'
 p.loc[ids,field]=sub.merge(p,how='left',on=rows+['ticker'])[field].values
for parent,derived in [(D/'freeze646.csv',D/'freeze647.csv'),(P/'early_646/ledger.csv',A/'ledger.csv')]:
 old=load(parent);base=old[old.rule=='SR'].set_index(k).sha256
 new=load(derived)
 for label in ['DG','QG','FG']:
  z=new[new.rule==label].set_index(k).sha256
  print(parent.name,label,'SHA',int((base==z).sum()),'of',len(base))
  assert len(z)==54 and (base==z).all()
a=load(A/'params.csv')
assert max(a.kkt.max(),p.kkt.max())<=1.e-9
table('params',p,a,rows+['ticker'])
g=load(D/'graph647.csv').drop(columns='n')
for key in ["left","right"]:g[key]=g[key].map(dict(enumerate(NAMES)))
table('graph',g,load(A/'graph.csv'),['branch','block','left','right'])
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()
assert not fail,len(fail)
print('PASS')
