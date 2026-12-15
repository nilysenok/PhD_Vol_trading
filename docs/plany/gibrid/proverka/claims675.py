from audit675 import *
print(hashlib.sha256((P/'deep_675/ANALIZ.md').read_bytes()).hexdigest())
m=use('maps675')
k=m.groupby('branch')[['ready','negative','positive']].sum()
print(k)
np.testing.assert_equal(k.loc[['full','T2019']].to_numpy(),[[8438,6050,2388],[17040,12207,4833]])
assert m.minimum.min()==15 and m.maximum.max()==16 and m.error.max()<2.23e-16 and m.cauchy.max()==0
s=use('support675')
assert s.active.sum()==124
for (br,h,t),g in s.groupby(['branch','h','signal']):
 assert g.active.sum()==(3 if br=='full' else 11)-int(h==22 and t=='A')
print(s.query("h==22 and signal=='A' and block=='2015Q2'")[['daysR','minR','minU','minL','minE','minG','minC','current']])
print('PASS')
