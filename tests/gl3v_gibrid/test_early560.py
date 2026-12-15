"""Reconcile K563 prefix exports, controls and admission failures."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(file):
    return pd.read_csv(ROOT/f'{file}.csv',float_precision='round_trip')


def test_cuts_and_tail_identity():
    a,b = read('early_560/COEF'),read('deep_560/COEF')
    assert len(a)==13*561 and len(b)==45*561
    pd.testing.assert_frame_equal(a,b.iloc[:len(a)],check_exact=True)
    assert not b.duplicated(['cut','h','ticker','k','model']).any()
    assert b.groupby('cut').size().eq(561).all()
    assert b.groupby(['cut','ticker','h'])[['n','c','d','hits','tail']].nunique().eq(1).all().all()
    z = b[b.active]
    assert z.hits.ge(22).all() and (z.hits<z.n).all()
    np.testing.assert_allclose(z.M+z.r*z.L,z.A,atol=1.e-14,rtol=1.e-14)
    np.testing.assert_allclose(z['tail']/z.hits,z.r,atol=1.e-14,rtol=1.e-14)
    assert z.largest.between(0.,1.).all()
    assert z.residual.ge(0.).all()
    assert (z['M']>=z.r).all()
    width = z.filter(regex=r'^b\d+$').notna().sum(axis=1)
    assert (width==(z.k.map({5:10,22:9,63:6})-z.model.eq('V').astype(int))).all()


def test_veto_and_brier():
    a = read('early_560/validation')
    b = read('early_559/validation')
    pd.testing.assert_frame_equal(a[KEYS+['n','zeros','control','v0']],
                                  b[KEYS+['n','zeros','control','v0']],check_exact=True)
    a['prev'] = b.model
    for name,col,n in [('unbounded','V',162),('extra','U',108)]:
        other = read('early_560/'+name).rename(columns={'loss':col})
        assert len(other)==n
        a = a.merge(other,how='left',on=KEYS,validate='one_to_one')
    assert a.U.isna().eq(a.k.eq(5)).all()
    a['win'] = a.model.lt(a[['control','v0','diagonal','prev','V','U']].min(axis=1))
    first = a[a.block.eq('2016')]
    assert len(first)==9 and first.model.gt(first.control).all()
    inner = a[a.block.str.contains('Q')]
    wins = inner.groupby(['branch','h','k']).win.sum()
    assert wins.loc['full'].max()<3 and wins.loc['T2019'].max()<9
    stats = read('early_560/severity')
    assert len(stats)==306
    tail = stats[stats.k.eq(63)&stats.h.eq(22)].groupby('branch')
    assert tail['hits'].sum().to_dict()=={'full':3325,'T2019':3243}
    assert tail['tail'].sum().to_dict()=={'full':117,'T2019':134}
    assert tail.brier.mean().gt(tail.brier0.mean()).all()
