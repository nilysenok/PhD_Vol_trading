import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('first_audit',Path('docs/plany/gibrid/proverka/paket_g005_first_audit.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_level_attribution_conserves_dividend_and_nonconvex_scale():
    K=np.array([1.]);L=np.array([3.]);F=.25*K+.75*L;V=2*F;D0=np.array([1.]);T=np.array([3.]);m=T*V/F
    wK,wL,k,l,D=a.attribution(K,L,m,T*D0)
    np.testing.assert_array_equal(wK+wL,m)
    np.testing.assert_allclose(k+l+D,T*(V+D0))
    assert (wK+wL).item()>1


def test_distinct_99_and_108_bases_and_exact_T_product(monkeypatch):
    raw=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2019-01-03']),'tp':pd.to_datetime(['2019-01-04']),'rv':[1.],'f_harj':[1.],'B':[3.]})
    monkeypatch.setattr(a.a123.prev,'source',lambda period,h:raw)
    monkeypatch.setattr(a.a123,'layers',lambda period,h:(np.array([12.]),np.array([5.]),np.array([1.])))
    monkeypatch.setattr(a.a99,'closes',lambda period:None)
    monkeypatch.setattr(a.a99,'ratios',lambda dates,index,N:(np.array([4. if N==63 else np.nan]),pd.DatetimeIndex(['2019-01-02'])))
    monkeypatch.setattr(a.a108,'observed',lambda period:None)
    monkeypatch.setattr(a.a108,'multipliers',lambda *args:np.array([3.]))
    p,values=a.reconstructed('synthetic',1)
    for name,expected in [('H99_N63',(12.,4.,2.)),('H99_N252',(6.,2.,1.)),('H108_N63',(36.,12.,6.))]:
        np.testing.assert_allclose(np.array(values[name]).ravel(),expected)


def test_DM_difference_uses_equal_paper_weights_not_equal_rows():
    p=pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2019-01-01','2019-01-02','2019-01-01'])})
    result=a.all_dm(p,pd.Series([1.,3.,7.]),1)
    np.testing.assert_allclose(result['delta_m17'],9/17)
    assert result['T']==2 and result['lag']==1
