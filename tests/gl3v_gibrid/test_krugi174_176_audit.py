from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit174',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi174_176.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-02']),
      'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-05']),
      'A':[1.,2.,3.],'K':[2.,3.,4.],'L':[3.,4.,5.],'M':[2.,2.,2.],'C':[1.5,1.5,1.5],'D':[1.,1.,1.],'rv':[10.,8.,.1]})


def test_simplex_order_count_and_mean_coordinates():
    assert a.NODES.shape==(15,3)
    assert list(map(tuple,a.NODES))==sorted(map(tuple,a.NODES))
    np.testing.assert_array_equal(a.NODES.sum(axis=1),np.ones(15))
    np.testing.assert_allclose(a.NODES.mean(axis=0),[1/3]*3)


def test_component_endpoints_and_non_linear_forms():
    p=sample()
    for n in (174,175,176):
        f=a.values(p,n)
        np.testing.assert_allclose(f[:,0],p.C*(p.M*p.L+p.D))
        np.testing.assert_allclose(f[:,4],p.C*(p.M*p.K+p.D))
        np.testing.assert_allclose(f[:,-1],p.C*(p.M*p.A+p.D))
    assert np.all(a.values(p,176)<=a.values(p,174)+1e-14)


def test_empty_history_means_equal_weights():
    p=sample();f=a.values(p,174)
    for k in (5,22,63):
        forecast,coord=a.mixtures(p,f,k)
        np.testing.assert_allclose(forecast[:2],f[:2].mean(axis=1))
        np.testing.assert_allclose(coord[:2],np.full((2,3),1/3))


def test_simultaneous_and_future_outcomes_excluded_including_other_asset():
    p=sample();p['date']=pd.Timestamp('2020-01-04')
    altered=p.copy();altered.loc[altered.tp.ge('2020-01-04'),'rv']*=1e6
    for n in (174,175,176):
        f=a.values(p,n)
        for k in (5,22,63):
            left=a.mixtures(p,f,k);right=a.mixtures(altered,f,k)
            np.testing.assert_array_equal(left[0],right[0]);np.testing.assert_array_equal(left[1],right[1])


def test_future_forecast_inputs_excluded_from_current_weights():
    p=sample();p['date']=pd.to_datetime(['2020-01-04','2020-01-06','2020-01-06'])
    altered=p.copy();altered.loc[altered.date.gt('2020-01-04'),['A','K','L','M','C','D']]*=100
    for n in (174,175,176):
        left=a.mixtures(p,a.values(p,n),22);right=a.mixtures(altered,a.values(altered,n),22)
        np.testing.assert_array_equal(left[0][:1],right[0][:1]);np.testing.assert_array_equal(left[1][:1],right[1][:1])
