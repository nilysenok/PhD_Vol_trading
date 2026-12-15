from score662 import *
import hashlib,gzip
print(hashlib.sha256((P/'deep_662/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'662.csv'))
 return t[~t.block.str.contains('Q')]
for name in 'input bars graph pair features opened'.split():
 path=D/(name+'662.csv')
 assert path.read_bytes()==gzip.decompress((D/(path.name+'.primary.gz')).read_bytes())
 print(name,'initial and new identical')
a=load(D/'freeze662.csv')
initial=pd.read_csv(D/'freeze662.csv.primary.gz',dtype={'block':str})
same=a.sha256==initial.sha256
print('SHA initial-final by rule',a[same].groupby('rule').size())
assert same[a.rule.isin(RULES[:11])].all()
for y,t in ext('graph').groupby('block'):
 u=t[t.ready==1]
 print(y,len(t),len(u),u.n.mean(),abs(u.D).mean())
 assert (u[['mA','e','HA']]==0).all().all()
 print('all zero on ready rows')
print(ext('params').query("h==22 and rule in ['SR','VR','AR']").groupby(['block','rule'])[['ready','capped','changed']].sum())
print(ext('counts').query("h==22 and rule in ['SR','VR','AR']").groupby(['block','rule']).different.sum())
print((ext('decomposition').query("h==22").set_index(['block','signal']).drop(columns=['branch','h'])*1e6).to_string())
print('PASS')
