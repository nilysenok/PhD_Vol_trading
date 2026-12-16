"""Only synthetic R1 active/private/common application checks."""
import numpy as np
from issue import issue
active=np.arange(17)<9;z=np.zeros((3,17,3));z[:,9:]=np.nan;z[1,0]=np.nan
c=np.ones((3,3))*.1;q=np.ones((3,2))*.2;q0=np.array([.2,.2]);parent=np.ones((3,17))
old=np.ones((3,17),bool);old[:,9:]=False;path=np.ones_like(old);known=np.array([1,1,0],bool)
c[2]=np.nan;q[2]=np.nan
beta=np.zeros((17,3));beta[:9]=.1
parameters={head:(beta.copy(),np.arange(n)*.01+.1) for head,n in [('N',1),('A',4),('V',6)]}
f,b,m=issue(z,c,q,q0,parent,active,old,path,known,parameters)
assert np.isnan(b[:,2]).all() and (f[:,2]==1).all()
assert np.isnan(b[:,1,0]).all() and (f[:,1,0]==1).all()
assert np.isfinite(b[:,:2,9:]).all() and (f[:,:2,9:]>1).all()
assert not m['private_ready'][:,9:].any() and m['common_only'][:2,9:].all()
np.testing.assert_array_equal(f[2],f[3]) # Constant query source equals fixed q0.
low=active.copy();low[8]=False
f,b,m=issue(z,c,q,q0,parent,low,old,path,known,parameters)
assert (f==1).all() and np.isnan(b).all() and not m['ready'].any()
print('PASS R1 mixedcommon/private NaNz, activeunknownKGE fallback, unknownsource, Kclamp, m8cold')
