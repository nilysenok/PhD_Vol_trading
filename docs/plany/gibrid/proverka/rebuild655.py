from score655 import *
cal=load(D/'opened655.csv')
p=load(D/'params655.csv')
s=load(D/'support655.csv')
print(s.groupby(['branch','signal','h']).active.sum())
x=p[p.state==-1].copy()
assert np.allclose(x.donorN,x.donorN.round(),atol=1.e-10,rtol=0.)
for mode in ['R','G','U','E']:
 grp=p.pivot(index=['branch','block','h','ticker'],columns='state',values=[mode+f for f in 'pac'])
 p0=grp[mode+'p'][-1];a0=grp[mode+'a'][-1];c0=grp[mode+'c'][-1]
 for z in range(4):
  freq=grp[mode+'p'][z];mark=grp[mode+'a'][z];base=grp[mode+'c'][z]
  full=base+freq*mark-c0-p0*a0
  additive=base-c0+(freq-p0)*a0+(mark-a0)*p0
  z0=full-additive-(freq-p0)*(mark-a0)
  assert abs(z0).max()<1.e-12
print('no history',x.loc[~x.history,['branch','block','h']].drop_duplicates())
u=load(D/'calibration655.csv')
assert (u.alerts==u.n).all() and (u.false_alert==u.n-u.positive).all()
for col in ['brier','mark','background']:
 t=u.pivot(index=['block','h'],columns='model',values=col)
 print(col,t.R-t.G)
print('PASS')
