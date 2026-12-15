from score660 import *
import hashlib
print(hashlib.sha256((P/'deep_660/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 t=load(D/(tag+'660.csv'));return t[~t.block.str.contains('Q')]
print(ext('graph').groupby('block').n.mean())
for rule,r in zip(['SR','VR','AR'],[[-122,75,-45,-11,255,-2193],[-181,-63,322,-59,-398,48],[111,88,28,-276,116,-1194]]):
 a=ext('ledger').pivot(index=['block','h'],columns='rule',values='loss')
 np.testing.assert_array_equal(((a.XP-a[rule])*1e6).round(),r)
for rule,r in zip(['XP','VR','AR'],[[4.83343,3.02621,7.95158,2.66909],[4.83092,3.02273,7.95146,2.66878],[4.83256,3.02464,7.95286,2.66755]]):
 a=ext('ledger').query("h==22 and rule==@rule")[['rmse','mae']].values.flatten()*1.e4
 print(rule,a)
 np.testing.assert_array_equal(a.round(5),r)
print(ext('decomposition').query("h==22").set_index(['block','signal']).between_date*1e6)
m=ext('groups').query("h==22 and block=='2018'").pivot(index=['axis','key'],columns='rule',values='dq')
for s in ['SR','VR','AR']:
 a=(m.XP-m[s])*1e6
 print(s,a.loc['ticker','MTLR'],a.loc['month','2018-03'])
print('PASS')
