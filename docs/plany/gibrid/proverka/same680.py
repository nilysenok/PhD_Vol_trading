from audit680 import *
cols='branch block s ticker ready days train current beta beta1 beta2'.split()
a=use('graph680')
pd.testing.assert_frame_equal(use('graph679')[cols],a[cols],check_exact=True)
assert (a.current!=1).all()
ok=a.ready==1
for k in 'SVA':
 for j in ('R1','R2'):
  assert a[j+k].between(0,1+1e-12).all()
 assert (a.loc[ok,'del'+k]<=1/a.loc[ok,'current']+1e-12).all()
assert (a[~ok].iloc[:,8:]==0).all().all()
print('same beta, sizes, support K682',len(a),sum(ok),'PASS')
