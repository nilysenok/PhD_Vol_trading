"""K575. Verify complete admission from the early artifacts."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(n,name):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


def test_validation():
    v = read(572,'validation')
    b = read(572,'calibration')
    old = read(571,'validation')
    cols = KEYS+['names','control','v0','n','zeros']
    pd.testing.assert_frame_equal(v[cols],old[cols],check_exact=True)
    pd.testing.assert_frame_equal(v[KEYS],b[KEYS])
    assert len(v)==162 and not v.duplicated(KEYS).any()
    assert b.n.eq(b.s_count+b.k_count+b.n_count).all()
    for prefix in 'pt':
        ps = b.loc[b.n.gt(0.),[prefix+k for k in 'skn']]
        np.testing.assert_allclose(ps.sum(axis=1),1.,atol=1.e-12,rtol=0.)
    assert (b.loc[b.k.eq(63),'brier']==b.loc[b.k.eq(63),'brier_t']).all()
    v = v.merge(read(572,'unbounded'),on=KEYS,validate='1:1')
    v['old'] = old.model
    v['win'] = v.model.lt(v[['control','v0','loss','diagonal','old']].min(axis=1))
    v['correct'] = b.brier.lt(b.brier_t)
    ext = v.block.str.len().eq(4)
    d = read(572,'diagnostics')
    dec = read(572,'decomposition').set_index(['branch','h','rule'])
    assert len(d)==306 and not d.duplicated(['branch','h','k','ticker']).any()
    assert v.loc[ext&v.win,['branch','h','k']].values.tolist()==[['T2019',1,5]]
    for (branch,h,k),rows in v.groupby(['branch','h','k']):
        outer = rows.loc[ext.reindex(rows.index)]
        q = rows.loc[~ext.reindex(rows.index)]
        assert len(outer)==1 and len(q)==(4 if branch=='full' else 12)
        tick = d[d.branch.eq(branch)&d.h.eq(h)&d.k.eq(k)]
        extra = outer.correct.item() if k!=63 else outer.model.item()<v.loc[
            v.branch.eq(branch)&v.h.eq(h)&v.k.eq(5)&ext,'model'].item()
        personal = dec.loc[(branch,h,f'P{k}'),'personal']<dec.loc[(branch,h,'I'),'personal']
        good = tick.better_t.sum()>=9 and tick.changed_v.gt(0).sum()>=9
        assert q.win.sum()<=(0 if branch=='full' else 1)
        assert not (outer.win.item() and extra and personal and good and 4*q.win.sum()>=3*len(q))


def test_coefficient_early():
    a = read(572,'COEF')
    assert len(a)==13*612 and not a.duplicated(['cut','h','ticker','k','b']).any()
    assert a.active.eq(a.eligible.ge(22)).all()
    z = a[a.active]
    assert z[['mult','direct','control']].gt(0.).all(axis=None)
    keys = ['cut','h','ticker','b']
    assert z.groupby(keys)[['control','direct']].nunique().eq(1).all(axis=None)
    np.testing.assert_array_equal(z.loc[z.k.eq(63),['ps','pk','pn']].values,
                                  z.loc[z.k.eq(63),['ts','tk','tn']].values)
