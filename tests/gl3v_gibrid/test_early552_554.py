"""Reconcile auxiliary early comparisons and verify empirical coverage."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEY = ['branch','h','k','block']


def read(n,name):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


@pytest.mark.parametrize('n',[552,553,554])
def test_control_and_rejection(n):
    v = read(n,'validation').merge(read(n,'unbounded'),on=KEY,validate='one_to_one')
    ref = read(549,'validation')
    assert len(v)==162
    pd.testing.assert_frame_equal(v[KEY+['n','zeros','control']],ref[KEY+['n','zeros','control']],check_exact=True)
    quarter = v[v.block.str.contains('Q')]
    better = quarter.model < quarter[['control','v0','diagonal','loss']].min(axis=1)
    rates = quarter.assign(win=better).groupby(KEY[:-1]).win.mean().unstack('branch')
    assert len(rates)==9 and (rates.min(axis=1)<.75).all()
    if n==554:
        assert (v[['control','model','v0','diagonal','loss']].nunique(axis=1)==1).all()


@pytest.mark.parametrize('n,n_models',[(552,1),(554,10)])
def test_parameters(n,n_models):
    key = ['cut','ticker','h']+(['model'] if n==554 else [])
    coef = pd.read_csv(ROOT/f'deep_{n}/COEF.csv',float_precision='round_trip')
    assert not coef.duplicated(key).any() and len(coef)==45*51*n_models
    pd.testing.assert_frame_equal(read(n,'COEF'),coef.iloc[:13*51*n_models],check_exact=True)
    cold = coef.n.lt(22) if n==554 else coef[['n_a','n_s']].min(axis=1).lt(22)
    assert np.array_equal(coef.pg.isna(),cold)
    assert coef.pg.dropna().between(0.,1.e-9).all()
    beta = coef.filter(regex=r'^b\d+$')
    assert beta.loc[cold].isna().all(axis=None)
    assert beta.loc[~cold].abs().max().max()<=1.
    if n==554:
        assert coef.loc[~cold,'c'].between(0.,1.,inclusive='neither').all()
        assert (read(n,'lead').available==0).all()


def test_projection_and_decision():
    d = read(552,'ray')
    v = read(552,'validation')
    assert len(d)==6 and (d.sse_P5<d.sse_E).all()
    p = v.loc[v.block.str.len().eq(4)&v.k.eq(5)&v.h.eq(22)]
    assert len(p)==2 and (p.model>p.diagonal).all()


def test_phase():
    d = read(553,'phase')
    v = read(553,'validation')
    p = v.loc[v.block.str.len().eq(4)&v.k.eq(5)].merge(d,on=['branch','h','n'],validate='one_to_one')
    assert len(p)==6
    np.testing.assert_allclose(p.diagonal-p.model,p.regret,atol=1.e-14)
    s = read(553,'diagnostics').query('k==63').copy()
    s['active'] = s.grid.where(s.n_pre.ge(22)&s.n_post.ge(22),0)
    keys = ['branch','h']
    vals = ['grid','unstable','active']
    pd.testing.assert_frame_equal(d.set_index(keys)[vals].sort_index(),s.groupby(keys)[vals].sum().sort_index())
