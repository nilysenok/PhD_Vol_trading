"""Independent synthetic checks for the registered DM_480 algebra."""
from pathlib import Path
import importlib.util
import numpy as np
spec=importlib.util.spec_from_file_location('a',Path(__file__).with_name('dm480_audit.py'));a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def tests():
 x=np.arange(1.,13.);y=np.arange(3.,15.)**1.1;lag=3;xc=x-x.mean();yc=y-y.mean();T=len(x)
 kernel=np.array([[max(0.,1-abs(i-j)/(lag+1)) if abs(i-j)<=lag else 0 for j in range(T)] for i in range(T)])
 np.testing.assert_allclose(a.covariance(x,y,lag),xc@kernel@yc/T,rtol=1e-12,atol=1e-14)
 for lam in (0.,.1,.5,1.):np.testing.assert_allclose(a.covariance(x-lam*y,x-lam*y,lag),a.covariance(x,x,lag)-2*lam*a.covariance(x,y,lag)+lam**2*a.covariance(y,y,lag),rtol=1e-12,atol=1e-14)
 assert a.lag_nw(2000,22)==21 and a.lag_nw(2000,1)==7
 b=.1+np.arange(8)*.01
 z=a.compatibility(2*b,b,float(b.sum()/2),1);assert z['intervals']==[dict(left=0.,right=.5,left_closed=True,right_closed=True)]
 z=a.compatibility(b,b,float(b.sum()),1);assert z['intervals']==[dict(left=0.,right=1.,left_closed=True,right_closed=False)]
 z=a.compatibility(2*b,b,float(b.sum()),1,critical=100);assert z['empty'] and z['intervals']==[]
 assert np.isnan(a.dm(np.ones(8),1)['dm']) and a.dm(np.ones(8),1)['p2']==1
 assert a.compatibility(np.ones(8)*2,np.ones(8),8.,1)['empty']
 f=a.waterfill(np.array([0.,.1,.2,.3]),.3,1);np.testing.assert_allclose(f['c'],.1,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(f['constructed_sum'],.3,rtol=1e-12,atol=1e-14)
 np.testing.assert_allclose(a.real_roots([1,-3,2]),[1,2],rtol=1e-12,atol=1e-14);assert a.real_roots([0,2,-1])==[.5] and a.real_roots([1,0,1])==[]
 print('PASS synthetic Bartlett matrix/cross covariance/quadratic,lag,closed accuracy endpoint,strict DM/variance endpoints,empty domain,zero variance,80-step waterfill,and roots; no real losses read')
if __name__=='__main__':tests()
