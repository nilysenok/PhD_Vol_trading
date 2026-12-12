"""Exact harmonic mixture contributions have state-dependent weights."""
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import paket_h37_core as author


def test_known_harmonic_weights_and_contributions(monkeypatch):
    p=pd.DataFrame(dict(ticker=['A'],date=pd.to_datetime(['2019-01-03']),tp=pd.to_datetime(['2019-01-04']),rv=[2.],f=[1.],f_harj=[9.],A=[5.],B=[3.]))
    monkeypatch.setattr(author,'inputs',lambda period,h:p.copy())
    monkeypatch.setattr(author.pd,'read_parquet',lambda path:p[author.KEY].assign(H37_G=3.75))
    q=author.frame('full',1)
    np.testing.assert_array_equal(q[['w_K11','w_K14','w_LGBM']],[[.1875,.1875,.625]])
    np.testing.assert_array_equal(q[['contribution_HARJ_K11','contribution_HARJ_K14','contribution_LightGBM_component']],[[.1875,1.6875,1.875]])
    np.testing.assert_array_equal(q.H37_G,[3.75])


def test_state_dependent_weights_swap_toward_harmonic_anchor(monkeypatch):
    p=pd.DataFrame(dict(ticker=['A'],date=pd.to_datetime(['2019-01-03']),tp=pd.to_datetime(['2019-01-04']),rv=[2.],f=[1.],f_harj=[1.],A=[1.],B=[3.]))
    monkeypatch.setattr(author,'inputs',lambda period,h:p.copy())
    monkeypatch.setattr(author.pd,'read_parquet',lambda path:p[author.KEY].assign(H37_G=1.5))
    q=author.frame('full',1)
    np.testing.assert_array_equal(q[['w_K11','w_K14','w_LGBM']],[[.375,.375,.25]])
    np.testing.assert_array_equal(q.H37_G,[1.5])
