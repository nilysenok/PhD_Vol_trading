"""K566. Audit the three rejection conditions on fixed early histories."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(file):
    return pd.read_csv(ROOT/f'{file}.csv',float_precision='round_trip')


def test_direct_controls_and_rejection():
    v = read('early_563/validation')
    ref = read('early_562/validation')
    cols = KEYS+['n','zeros','control','v0','names']
    pd.testing.assert_frame_equal(v[cols],ref[cols],check_exact=True)
    v['prev'] = ref.model
    v = v.merge(read('early_563/unbounded'),on=KEYS,validate='one_to_one')
    extra = read('early_563/extra').pivot(index=KEYS[:-1],columns='k',values='loss')
    assert set(extra)=={5,63} and extra.shape==(54,2) and not extra.isna().any(axis=None)
    v = v.join(extra.rename(columns={5:'U',63:'K'}),on=KEYS[:-1])
    v.loc[v.k.ne(63),'K'] = np.nan
    assert len(v)==162 and v.names.eq(17).all()
    assert v.groupby(KEYS[:3]).diagonal.nunique().eq(1).all()
    win = v.model.lt(v[['prev','control','v0','diagonal','loss','U','K']].min(axis=1))
    assert not win[v.block.str.len().eq(4)].any()
    assert v[win].groupby(['branch','h','k']).size().max()==2


def test_mechanisms_and_counts():
    d = read('early_563/diagnostics')
    assert len(d)==102 and not d.duplicated(['branch','h','ticker']).any()
    assert (d.common+d.personal+d.unknown).eq(d['tail']).all()
    assert (d.n_eff<=d.n).all() and (d.n_eff>0).all()
    assert d.changed5.sum()==2 and d.violations.sum()==2
    assert d[d.h.eq(22)].changed5.sum()==0
    assert d.changed22.eq(d.available).all() and d.changed63.eq(d.available).all()
    x = d.groupby(['branch','h'])[['score_p','score_v']].sum()
    assert x.score_p.gt(x.score_v).all()
    p = read('early_563/decomposition')
    np.testing.assert_allclose(p.market+p.personal,p.total,rtol=1.e-12,atol=1.e-14)


def test_roles_and_linear_additivity():
    x = read('deep_563/COEF')
    early = read('early_563/COEF')
    assert len(x)==45*714 and len(early)==13*714
    pd.testing.assert_frame_equal(x.iloc[:len(early)],early,check_exact=True)
    q = x.set_index(['cut','h','ticker','model'],verify_integrity=True)
    assert q.groupby(level=[0,1,2]).size().eq(14).all()
    assert x.active.eq((x.n>=22)&x.c.gt(0.)).all()
    w = q[q.active].filter(regex=r'^b\d+$')
    width = np.where(w.index.get_level_values('model').str.startswith(('market','personal')),6,12)
    np.testing.assert_array_equal(w.notna().sum(axis=1),width)
    for a,b,c in [('C','D','R'),('A','T','D')]:
        u,v,t = (w.xs(k,level='model') for k in (a,b,c))
        np.testing.assert_allclose(u+v,t,rtol=1.e-9,atol=1.e-9)


def test_early_registry():
    x = read('g006/knowledge/EARLY_561_563')
    assert len(x)==594 and x.attempts.sum()==594 and x.openings.eq(0).all()
    assert not x.duplicated(['round',*KEYS,'field']).any()
    assert x.groupby('round').size().tolist()==[162,162,270]
