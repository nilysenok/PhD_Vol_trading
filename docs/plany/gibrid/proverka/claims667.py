from score667 import *
print(hashlib.sha256((P/'deep_667/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'667.csv'))
 if tag=='ledger':
  print('used',t.n.sum())
  assert t.n.sum()==1572786
 return t[~t.block.str.contains('Q')]
x=ext('ledger');z=x.pivot(index=['block','h'],columns='rule',values='loss')
u=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1e6
print(u)
np.testing.assert_array_equal(u.round(),[[-451,91,-1624],[156,203,-1862],[-193,-3739,-11763],[947,2217,1450],[90,5569,970],[-199,-1872,-418]])
assert (z.VU<z.VR).all() and (z.VC<z.VR).all() and (z.SR<z.SG).all()
assert (z.AE<z.AR)[z.index.get_level_values(1)==22].all()
p=ext('params')
q=p[(p.h==22)&p.rule.isin(['SR','VR','AR'])].groupby(['block','rule']).agg(dict(theta='mean',ready='sum',capped='sum',changed='sum'))
print(q)
assert (q.changed==q.ready).all() and q.capped.sum()==0
np.testing.assert_array_equal(q['theta'].to_numpy()[[2,5,0,3]].round(6),[.04668,.076103,-.068248,.028493])
l=x[(x.h==22)&x.rule.isin(['XP','SR','VR','AR'])].sort_values(['block','rule'])
np.testing.assert_array_equal((l[['rmse','mae']]*1.e4).round(4),[[4.9513,3.1342],[4.8387,3.0332],[4.8728,3.0912],[4.8334,3.0262],[7.952,2.6681],[7.9519,2.6695],[7.9638,2.7505],[7.9516,2.6691]])
e=ext('decomposition').query('h==22')
print((1.e6*e[['level','sorting','cost','within_date','between_date']]).to_string())
np.testing.assert_array_equal((e[['level','sorting','cost']]*1.e6).round(),[[-114,-32,47],[-3503,1178,1414],[-2423,-5718,3622],[8,-200,6],[2597,-686,3783],[55,41,514]])
print('PASS')
