import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
spec=importlib.util.spec_from_file_location('audit90',Path('docs/plany/gibrid/proverka/krugi90_92.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def data():
    p=pd.DataFrame({'ticker':['A','B'],'date':pd.to_datetime(['2019-01-03']*2),'rv':[1.,4.],'P':[1.,1.],'baseline':[.9,1.1],'f_harj':[1.,1.],'event':False})
    return p


def test_analytic_group_minimum_matches_independent_scalar_search():
    p=data();lower,_=a.bound(p,90,'DAY');z=p.rv.to_numpy()
    result=minimize_scalar(lambda logc:np.sum((z*np.exp(-logc)-1-np.log(z)+logc)/17),bounds=(-5,5),method='bounded',options={'xatol':1e-12})
    np.testing.assert_allclose(lower,result.fun,rtol=1e-11,atol=1e-14)


def test_class_boundaries_are_inclusive_central():
    p=data();day,_=a.bound(p,90,'DAY');third,_=a.bound(p,90,'THIRD')
    np.testing.assert_allclose(third,day)
    p['baseline']=[.899,1.101];outside,_=a.bound(p,90,'THIRD')
    np.testing.assert_allclose(outside,0.,atol=1e-14)


def test_zeroed_rows_do_not_renormalize_other_weights():
    p=pd.DataFrame({'ticker':['A','A'],'date':pd.to_datetime(['2019-01-03','2019-01-04']),'rv':[10.,np.exp(2)],'P':1.,'baseline':1.,'f_harj':1.,'event':[True,False]})
    value,free=a.bound(p,91,'POINT')
    assert free==1;np.testing.assert_allclose(value,(np.exp(2)-1-2)/34)


def test_calendar_window_inclusive_and_rebuilt_in_slice():
    p=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2021-12-25','2021-12-26','2022-01-01','2022-02-01']),'event':[False,False,True,False]})
    np.testing.assert_array_equal(a.free_rows(p,'WEEK'),[True,True,True,False])
    past=p.loc[p.date.dt.year.eq(2021)].reset_index(drop=True)
    np.testing.assert_array_equal(a.free_rows(past,'MONTH'),False)


def test_all_free_group_contributes_zero():
    p=data();p['event']=True
    value,free=a.bound(p,92,'POINT')
    assert value==0 and free==len(p)


def test_lower_bound_nesting():
    p=data();p.loc[0,'event']=True
    day,_=a.bound(p,90,'DAY');point,_=a.bound(p,92,'POINT')
    assert 0<=point<=day
