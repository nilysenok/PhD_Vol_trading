from score652 import *
def get(tag):return load(D/(tag+'652.csv'))
p=get('params');g=get('graph');cal=get('opened')
first=cal.groupby(['branch','block']).d.min()
for key,z in g.groupby(['branch','block']):
 assert z['last'].max()<first[key]
 assert z.n.nunique()==1
 assert np.max(abs(z.A.values.reshape(17,17).diagonal()-z.J0.values.reshape(17,17).diagonal()))==0
print(g.groupby(['branch','block'])[['n','last','q']].first())
assert (p.loc[p.rule.str[-1]=='E',['theta5','scale5','center5']]==0).all().all()
print('max kkt',p.kkt.max(),'capped',p.capped.sum())
for name,q in p.groupby(['branch','block','h',p.rule.str[0],'ticker']):
 assert (q[[s+str(i) for s in ['scale','center'] for i in range(5)]].nunique()==1).all()
 if q.days.min()>=22:
  x=q.set_index(q.rule.str[-1])
  assert abs(x.loc['R','center5']-x.loc['G','center5']-x.loc['U','center5'])<1.e-12
print('PASS')
