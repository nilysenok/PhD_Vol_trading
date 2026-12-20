"""Prediction stability tests on arbitrary synthetic labels, no share data."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import pytest

import stable_observed as s
import test_observed as original


class TestAvailability(original.Availability):
    def setUp(self):
        super().setUp()
        handle=patch.object(original,'predict',s.predict)
        handle.start()
        self.addCleanup(handle.stop)


def test_scale():
    x=np.array([[-1e-14,1.],[1e-14,1.+1e-14]])
    y=np.array([[2e-14,2.]])
    u,v=s.standard(x,y)
    assert u.shape==(2,1) and v[0,0]==2
    assert s.standard(x,y,True)[0].shape==(2,0)


def test_quadratic_roundoff():
    x=np.array([[-1.],[np.nextafter(1.,2.)]]*10)
    y=np.array([[10.]])
    old=s.c._standard(s.c._quadratic(x),s.c._quadratic(y))
    assert np.abs(old[1]).max()>1e16
    u,v=s.standard(s.c._quadratic(x),s.c._quadratic(y),True)
    assert u.shape==(20,1) and np.abs(v).max()<11.


def test_balanced_pairs():
    a,b,m=original.panel()
    a=[replace(r,x=(1. if i%2 else -1.,1.),z=(0.,),gross=float(i%2)) for i,r in enumerate(a[:8])]
    # One ULP changes a square without giving credible support for a new level.
    a[1]=replace(a[1],x=(np.nextafter(1.,2.),1.))
    b=[replace(r,x=(2.,1.),z=(0.,)) for r in b]
    steps,c=s.predict(a,b,np.ones(len(a),bool),np.ones(len(b),bool))
    assert c[s.c.QUAD]==1
    assert max(np.max(np.abs(v)) for v in steps.values())<2.


def test_training_only():
    a,b,m=original.panel()
    scores,c=s.predict(a,b,m,m)
    alt=replace(b[-1],gross=-1e9,x=(1e6,0.))
    again,d=s.predict(a,b+[replace(alt,symbol='other')],m,np.r_[m,False])
    assert c==d
    for k in scores:
        np.testing.assert_array_equal(scores[k],again[k][:-1])


def test_dependence():
    a=np.arange(20.)[:,None]
    x=np.column_stack([a, a+np.sin(a)*1e-12])
    p,q=s.innovation(x,np.array([[20.,0.]]),a,np.array([[20.]]))
    assert p.shape[1]==q.shape[1]==0


@pytest.mark.parametrize('bad',[np.inf,-np.inf,np.nan])
def test_bad_value(bad):
    with pytest.raises(ValueError):
        s.standard([[0.],[1.]],[[bad]])
