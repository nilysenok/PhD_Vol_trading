from pre700a import *
def sheet(name):return pd.read_csv(D/(name+'700.csv'),float_precision='round_trip')
def outer(x):
 return x[((x.branch=='full')&(x.year==2016))|((x.branch=='T2019')&(x.year==2018))]
def detail(name):
 x=sheet(name);x['year']=x.quarter.str[:4].astype(int)
 return outer(x)
a=outer(sheet('annual'))
p=detail('profile');q=detail('quarter')
Q=p[p.ticker=='ALL'].merge(q,on=['branch','quarter','channel','h','year'],suffixes=['','_flag'])
PERS=p[p.ticker!='ALL']
assert a.personal.max()==2 and a.enough.sum()==0
assert set(zip(a.year[a.common==1],a.channel[a.common==1],a.h[a.common==1]))=={(2016,'V',22),(2016,'A',5),(2018,'V',1)}
print(a.to_string(index=False))
print(q.groupby(['year','h','channel'])[['W','J','lo','opposite']].sum())
print(Q[Q.h==22][['quarter','channel','n','W','J','D','H','U','lo','hi','false_rate','cost','tail','bound','margin']].to_string(index=False,float_format='%.7f'))
z=PERS.groupby(['year','h','channel','ticker'])[['W','J','lo']].min()
print(z[(z>1.e-10).all(axis=1)])
print('PASS')
