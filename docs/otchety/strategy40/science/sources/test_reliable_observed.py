"""Only invented finite arrays. No fitted market coefficients or outcomes."""
from inspect import getsource
from unittest.mock import patch
import numpy as np
import pytest
from scipy.linalg import svd
import reliable_observed as r
import stable_observed as s
import test_observed as original


class TestAvailability(original.Availability):
    def setUp(self):
        super().setUp()
        handle=patch.object(original,'predict',r.predict)
        handle.start()
        self.addCleanup(handle.stop)


def test_same_predictions_code():
    assert getsource(s.predict)==getsource(r.predict)
    old=getsource(s.innovation)
    assert old.replace('np.linalg.lstsq(d,z,rcond=TOL)[0]', 'solve(d,z)')==getsource(r.innovation)
    assert s.standard is r.standard and r.TOL==2.**-26


@pytest.mark.parametrize('shape',[(30,276,6),(90,90,4),(150,41,2),(251,33,1),(90,256,6)])
def test_rank_and_projection(shape):
    n,k,p=shape
    g=np.random.default_rng(42)
    a=g.normal(size=(n,k))
    a[:,0]=1.
    a[:,k//2:]=a[:,1:2]*np.arange(k-k//2)
    a[-1,-1]+=1.e-10
    z=g.normal(size=(n,p))
    old_a,old_z=a.copy(),z.copy()
    b=r.solve(a,z)
    np.testing.assert_array_equal(a,old_a)
    np.testing.assert_array_equal(z,old_z)
    u,d,vt=svd(a,full_matrices=False,lapack_driver='gesvd')
    keep=d>d[0]*2.**-26
    rank=int(keep.sum())
    assert rank==k//2 or rank==n
    coords=np.einsum('ni,np->ip',u[:,keep],z,optimize=False)
    expected=np.einsum('ik,ip->kp',vt[keep],coords/d[keep,None],optimize=False)
    np.testing.assert_allclose(b,expected,rtol=1.e-10,atol=2.e-12)
    np.testing.assert_allclose(np.einsum('nk,kp->np',a,b),np.einsum('ni,ip->np',u[:,keep],coords),
                               atol=2.e-11,rtol=1.e-10)


def test_threshold_and_zero():
    a=np.diag([1.,2.*s.TOL,0.5*s.TOL,0.])
    np.testing.assert_array_equal(r.solve(a,np.ones((4,1)))[:,0],[1.,2.**25,0.,0.])
    with patch.object(r,'lstsq',side_effect=AssertionError):
        assert r.solve(a,np.zeros((4,0))).shape==(4,0)


def test_error_stays_terminal():
    a=np.eye(2)
    with patch.object(r,'lstsq',side_effect=np.linalg.LinAlgError('SVD')):
        with pytest.raises(np.linalg.LinAlgError):
            r.solve(a,a)
    with patch.object(r,'lstsq',return_value=(a,None,1,np.ones(2))):
        with pytest.raises(ArithmeticError):
            r.solve(a,a)
    with pytest.raises(ValueError):
        r.solve(a,a*np.nan)
    with pytest.raises(ValueError):
        r.solve(a,a[0])


def test_failure_of_old_solver_and_agreement():
    a,b,m=original.panel()
    expected,counts=s.predict(a,b,m,m)
    with patch.object(np.linalg,'lstsq',side_effect=np.linalg.LinAlgError('no convergence')):
        with pytest.raises(np.linalg.LinAlgError):
            s.predict(a,b,m,m)
        values,actual=r.predict(a,b,m,m)
    assert counts==actual
    for name in values:
        np.testing.assert_allclose(values[name],expected[name],rtol=1.e-11,atol=1.e-12)
