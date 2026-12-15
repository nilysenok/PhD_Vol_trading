from score672 import *
print(hashlib.sha256((P/'deep_672/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 z=load(D/(tag+'672.csv'))
 return z[~z.block.str.contains('Q')]
law=load(D/'maps672.csv')
print(law.query("block=='2015Q1' and ticker=='IRAO'").rho.values)
print(ext('maps').groupby('block')[['shrink','tv']].median().to_string(float_format='%.10f'))
print(law.tv.min(),law.tv.max())
assert (law[['gap0','gap1']]>0).all().all()
u=ext('ledger');z=u.pivot(index=['block','h'],columns='rule',values='loss')
x=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1.e6
print(x)
np.testing.assert_array_equal(x.round(),[[159,389,-507],[-2034,65,21],[-6232,-1848,1640],[1342,497,86],[-1698,136,4483],[-2000,-171,2212]])
assert (z.AC<z.AR).all()
s=ext('decomposition').query("h==22 and signal=='AR'")
print((s[['level','sorting','cost','within_date','between_date']]*1.e6).to_string())
print(ext('params').query("rule=='AR' and h==22").groupby('block').agg(dict(theta='mean',capped='sum')).to_string(float_format='%.10f'))
t=u[(u.h==22)&u.rule.isin(['XP','SR','VR','AR'])]
print((1.e4*t[['rmse','mae']]).to_string(float_format='%.10f'))
np.testing.assert_array_equal((t[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.9107,3.1706],[4.8540,3.0541],[4.8142,3.0049],[7.9516,2.6691],[7.95,2.6589],[7.9536,2.6783],[7.9454,2.6601]])
print('PASS')
