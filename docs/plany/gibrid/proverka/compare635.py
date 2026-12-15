from base635 import *
def load(filename):return pd.read_csv(filename,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
k=['branch','block','h']
for tag,ids in [('counts',rows+['ticker']),('decision',['branch','h','signal']),('groups',rows+['axis','key']),('gains',k+['signal','parent']),('ledger',rows)]:
 a=load(D/(tag+'635.csv'))
 b=load(A/(tag+'.csv'))
 if tag=='ledger':b=b.drop(columns='sha256')
 table(tag,a,b,ids)
old=load(D/'support635.csv')
assert len(old)==48
table('support',old.drop(columns=['rows','transitions','history','names','local']).rename(columns={'dates':'training','active':'available','pairs':'transitions','second':'eligible','prior':'training_days','opened':'personal','feedback':'active'}),load(A/'support.csv'),k)
cal=load(D/'opened635.csv').rename(columns={'O':'pending','P':'closed','oj':'jo','ov':'vo','pj':'jp','pv':'vp'})
table('dates',cal,load(A/'dates.csv'),['branch','block','s','ticker'])
cov=load(D/'summary635.csv').rename(columns={'pairs':'origins','targets':'first','two':'previous','same':'matched'})
table('coverage',cov,load(A/'coverage.csv'),k)
assert (A/'source.txt').read_bytes()==(P/'early_618/storage.txt').read_bytes()

fields=dict(channel='signal',model='kind',z='state',N='active_days',mg='wG',mu='wU',ng='nG',nu='nU',pg='pG',pu='pU',g0='m0G',g1='m1G',u0='m0U',u1='m1U',gm='directG',um='directU',ge='gapG',ue='gapU')
p=load(D/'params635.csv').rename(columns=fields)
p.loc[p.signal=='*',['signal','kind','state']]=['all','all',-1]
b=load(A/'params.csv')
table('params',p,b,k+['signal','kind','state','ticker'])
for df in p,b:
 for level in 'GU':
  prob=df['p'+level]
  assert prob.between(0,1,inclusive='neither').all()
  direct=df['direct'+level]
  assert (df['gap'+level]<=1.e-11+1.e-10*abs(direct)).all()
  np.testing.assert_allclose(direct,(1-prob)*df['m0'+level]+prob*df['m1'+level],atol=1.e-11,rtol=1.e-10)
  print('gaps',level,df['gap'+level].max())
events=load(D/'events635.csv').rename(columns=dict(channel='signal',z='state',s1='z1',s0='z0'))
table('events',events,load(A/'events.csv'),k+['signal','state','ticker'])
cal=[]
for r in load(D/'calibration635.csv').to_dict('records'):
 for q,kind in enumerate(['all','state']):
  for l in 'GU':
   cal.append(dict(branch=r['branch'],block=r['block'],h=r['h'],signal=r['channel'],kind=kind,level=l,brier=r['b'+str(q)+l.lower()],severity=r['e'+str(q)+l.lower()]))
table('calibration',pd.DataFrame(cal),load(A/'calibration.csv'),k+['signal','kind','level'])
assert not fail,len(fail)
print('PASS')
