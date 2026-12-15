"""K571 admission on the two development prefixes."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(n,name):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


def test_validation():
    frame = read(568,'validation')
    merged = frame.merge(read(568,'unbounded'),on=KEYS,validate='1:1')
    other = read(567,'validation')
    pd.testing.assert_frame_equal(merged[KEYS],other[KEYS])
    assert len(merged)==162
    merged['old'] = other.model
    win = merged.model.lt(merged[['old','control','diagonal','v0','loss']].min(axis=1))
    # Every candidate already fails the necessary joint loss comparisons.
    assert not win[merged.block.str.len().eq(4)].any()
    assert win.groupby([merged.branch,merged.h,merged.k]).sum().groupby('branch').max().to_dict()=={
        'full':0,'T2019':1}
    h1 = merged.h.eq(1)&merged.k.eq(22)
    np.testing.assert_array_equal(merged.loc[h1,'model'],merged.loc[h1,'diagonal'])
    cal = read(568,'calibration')
    pd.testing.assert_frame_equal(merged[KEYS],cal[KEYS])
    assert (cal.n==cal.s_count+cal.k_count+cal.n_count).all()
    assert cal.loc[cal.n.gt(0),'brier'].between(0.,2.).all()
    for c in ('p','t'):
        a = cal.loc[cal.n.gt(0),[c+k for k in 'skn']]
        np.testing.assert_allclose(a.sum(axis=1),1.,atol=1.e-12,rtol=0.)
    assert cal.loc[cal.k.eq(5)&cal.h.eq(22)&cal.block.str.len().eq(4),'s_count'].tolist()==[95,40]
    coef = read(568,'COEF')
    assert len(coef)==13*612 and not coef.duplicated(['cut','ticker','h','k','b']).any()
    assert (coef.active==coef.eligible.ge(22)).all()
    assert coef.loc[coef.active,['mult','control','direct']].gt(0.).all(axis=None)
