from score668 import *
print(hashlib.sha256((P/'deep_668/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'668.csv'))
 if tag=='ledger':assert t.n.sum()==1572786
 return t[~t.block.str.contains('Q')]
x=ext('ledger');z=x.pivot(index=['block','h'],columns='rule',values='loss')
u=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1e6
np.testing.assert_array_equal(u.round(),[[-612,489,-226],[986,1423,-591],[304,282,-10463],[-468,178,2511],[767,1802,1136],[1771,715,-113]])
assert (z.VR<z.XP).all() and (z.AL<z.AR).all() and (z.AU<z.AR).all()
np.testing.assert_array_equal(((z.VG-z.VR)*1e6).round(),[6980,10330,15590,-2916,-4870,-5969])
print('all V h22 gains',z[z.index.get_level_values(1)==22][['VR','VU','VE','VL','VC']])
p=ext('params')
q=p[p.rule.isin(['SR','VR','AR'])].groupby(['block','h','rule']).agg(dict(theta='mean',ready='sum',capped='sum',changed='sum'))
print(q.to_string(float_format='%.10f'))
v=q.xs('VR',level=2)
assert (v.theta>0).all()
np.testing.assert_array_equal(v.xs(22,level=1).capped,[0,1])
np.testing.assert_array_equal(v.xs(22,level=1).theta.round(6),[.007326,.007903])
np.testing.assert_array_equal(abs(q.xs('AR',level=2).xs(22,level=1).theta).round(6),[.070778,.003073])
l=x[(x.h==22)&x.rule.isin(['XP','SR','VR','AR'])].sort_values(['block','rule'])
np.testing.assert_array_equal((l[['rmse','mae']]*1.e4).round(4),[[4.9329,3.1310],[4.8189,3.01],[4.83,3.0212],[4.8334,3.0262],[7.9519,2.6706],[7.9473,2.6602],[7.9489,2.66],[7.9516,2.6691]])
e=ext('decomposition').query('h==22')
print((1.e6*e[['level','sorting','cost','within_date','between_date']]).to_string())
np.testing.assert_array_equal((e[['level','sorting','cost']]*1.e6).round(),[[564,635,895],[191,130,39],[-3412,-3230,3822],[-219,2395,405],[-174,1043,154],[21,-129,6]])
print('PASS')
