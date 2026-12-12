"""Oracle lower bound is diagnostic and only constrains its declared hull."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug54_core as author
spec=importlib.util.spec_from_file_location('audit54',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug54.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_known_interval_minima_and_boundaries():
    rv=np.array([.5,1.,1.5,2.,4.]);low=np.ones(5);high=np.full(5,2.)
    expected=[-.5-np.log(.5),0.,0.,0.,1-np.log(2)]
    np.testing.assert_allclose(author.minimum_loss(rv,low,high),expected,rtol=0,atol=1e-14)


def test_independent_logarithmic_formula_and_scale_invariance():
    rng=np.random.default_rng(42);low=rng.lognormal(-8,1,1000);high=low*rng.uniform(1,10,1000);rv=low*rng.uniform(.1,20,1000)
    expected=audit.minimum_loss(rv,low,high)
    np.testing.assert_allclose(author.minimum_loss(rv,low,high),expected,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(author.minimum_loss(rv*5000,low*5000,high*5000),expected,rtol=1e-11,atol=1e-12)


def test_enlarging_hull_cannot_increase_lower_loss():
    rv=np.array([.1,1.,2.,100.]);low=np.ones(4);high=np.full(4,3.)
    first=author.minimum_loss(rv,low,high);second=author.minimum_loss(rv,low/2,high*2)
    assert np.all(second<=first)


def test_invalid_interval_refused():
    with pytest.raises(ValueError):author.minimum_loss(np.ones(2),np.array([0.,2.]),np.ones(2))


def test_mean_per_paper_not_mean_per_row():
    p=pd.DataFrame({'ticker':['A','A','B']})
    assert author.m17_loss(p,np.array([0.,2.,6.]))==3.5


def test_raw_vertices_do_not_filter_future_targets(monkeypatch):
    p=pd.DataFrame(dict(ticker=['A','A'],date=pd.to_datetime(['2019-01-03','2019-01-04']),tp=pd.to_datetime(['2019-01-04','2019-01-05']),rv=[0.,-1.],f=[1.,2.],f_harj=[2.,3.]))
    monkeypatch.setattr(author,'load',lambda *args:(p.copy(),[]))
    monkeypatch.setattr(author.chtenie,'zagruzit',lambda *args,**kwargs:(p.copy(),p.copy()))
    author.vertices.cache_clear();result=author.vertices('full',1)
    assert len(result)==2 and result.K11_h1.tolist()==[1.,2.]
    author.vertices.cache_clear()
