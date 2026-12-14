"""Check the recorded early controls against their registered support."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEY = ['branch','h','k']


def read(n,name):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


@pytest.mark.parametrize('n',[549,550,551])
def test_control_and_support(n):
    v = read(n,'validation')
    assert len(v)==162 and not v.duplicated(KEY+['block']).any()
    ref = read(548,'validation')
    np.testing.assert_array_equal(v.control,ref.v0)
    pd.testing.assert_frame_equal(v[KEY+['n','zeros','block']],ref[KEY+['n','zeros','block']])
    d = read(n,'diagnostics')
    assert not d.duplicated(KEY+['ticker']).any() and len(d)==306
    warm = (d.n_a>=22)&(d.n_s>=22)
    assert (d.loc[~warm,'available']==0).all()
    if n==549:
        assert (d.short+d.day<=d.available).all()
    if n==550:
        assert (d.loc[d.j==d.common,'changed']==0).all()
        assert (d.changed<=d.available).all()
    if n==551:
        assert (d.raised+d.lowered+d.veto<=d.eligible).all()
        assert (d.eligible<=d.available).all()
    quarter = v[v.block.str.contains('Q')]
    better = quarter.model<quarter[['control','v0','diagonal']].min(axis=1)
    rates = quarter.assign(win=better).groupby(KEY).win.mean().unstack('branch')
    assert (rates.min(axis=1)<.75).all()


def test_rotations():
    d = read(550,'diagnostics')
    t = read(550,'transfer')
    assert len(t)==288 and not t.duplicated(KEY+['shift']).any()
    for key,v in t.groupby(KEY):
        j = d.set_index(KEY).sort_index().loc[key].sort_values('ticker').j.to_numpy()
        s = v.sort_values('shift')
        np.testing.assert_array_equal(s['shift'],np.arange(1,17))
        np.testing.assert_array_equal(s.changed_names,[(np.roll(j,-i)!=j).sum() for i in range(1,17)])
        assert (s.loc[s.changed_names==0,'changed_rows']==0).all()


def test_timing():
    v = read(551,'validation')
    v = v[v.block.str.len()==4].set_index(KEY).sort_index()
    t = read(551,'timing').set_index(KEY,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(t.index,v.index)
    np.testing.assert_array_equal(t.n,v.n)
    np.testing.assert_allclose(t.own,v.model-v.v0,atol=1.e-14,rtol=1.e-12)
    np.testing.assert_allclose(t.advantage,t.placebo-t.own,atol=1.e-14,rtol=1.e-12)
    assert (t.mixed<=read(551,'diagnostics').groupby(KEY).available.sum()).all()
