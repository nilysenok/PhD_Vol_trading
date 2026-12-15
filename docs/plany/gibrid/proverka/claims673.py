from score673 import *
print(hashlib.sha256((P/'deep_673/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 z=load(D/(tag+'673.csv'))
 return z[~z.block.str.contains('Q')]
print('error',load(P/'early_673/law.csv').error.max(),load(D/'maps673.csv').error.max())
print(load(D/'support673.csv').query('h==22').groupby('signal').peakR.max().to_string(float_format='%.10f'))
u=ext('ledger');z=u.pivot(index=['block','h'],columns='rule',values='loss')
x=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1.e6
print(x)
np.testing.assert_array_equal(x.round(),[[105,109,-200],[-154,-65,238],[-263,-201,-32],[2866,2697,-110],[726,57,-62],[-102,127,20]])
s=ext('decomposition').query("h==22 or (h==1 and signal=='SR')")
print(s[['block','h','signal']].join(s[['level','sorting','cost','within_date','between_date']]*1.e6).to_string())
print('V h22 to U,L',((z.VU-z.VR)*1.e6).xs(22,level=1),((z.VL-z.VR)*1.e6).xs(22,level=1))
p=ext('params');assert p[(p.h==22)&p.rule.isin(['SR','VR','AR'])].capped.sum()==0
t=u[(u.h==22)&u.rule.isin(['XP','SR','VR','AR'])]
print((1.e4*t[['rmse','mae']]).to_string(float_format='%.10f'))
np.testing.assert_array_equal((t[['rmse','mae']]*1.e4).round(4),[[4.8334,3.0262],[4.8348,3.0317],[4.8352,3.0279],[4.8316,3.0187],[7.9516,2.6691],[7.9516,2.6683],[7.9521,2.6743],[7.9517,2.6703]])
k=['branch','block','h','signal']
a=load(D/'decomposition673.csv').set_index(k).sort_index()
b=load(P/'early_673/decomposition.csv').set_index(k).sort_index()
print('sign discrepancies',(np.sign(a)!=np.sign(b[a.columns])).sum())
print('PASS')
