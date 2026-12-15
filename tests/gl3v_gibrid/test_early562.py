"""K565. Time seals, admission and invariance of matched controls."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(file):
    return pd.read_csv(ROOT/f'{file}.csv',float_precision='round_trip')


def test_decision_paired_562():
    v = read('early_562/validation')
    old = read('early_561/validation')
    cols = KEYS+['n','zeros','control','v0','names']
    pd.testing.assert_frame_equal(v[cols],old[cols],check_exact=True)
    v['prev'] = old.model
    v = v.merge(read('early_562/unbounded'),on=KEYS,validate='one_to_one')
    assert len(v)==162 and v.names.eq(17).all()
    v['win'] = v.model.lt(v[['prev','control','v0','diagonal','loss']].min(axis=1))
    inner = v[v.block.str.contains('Q')]
    assert not inner[inner.branch=='full'].win.any()
    assert inner.groupby(['branch','h','k']).win.sum().max()==1
    assert set(map(tuple,v.loc[v.win&~v.block.str.contains('Q'),KEYS].values))=={
        ('T2019','2018',5,5),('T2019','2018',22,5)}
    table = v[v.k.isin([5,22])].pivot(index=KEYS[:-1],columns='k',values='diagonal')
    np.testing.assert_array_equal(table[5],table[22])
    decomp = read('early_562/decomposition')
    np.testing.assert_allclose(decomp.market+decomp.personal,decomp.total,rtol=1.e-12,atol=1.e-14)


def test_diagnostics_562():
    d = read('early_562/diagnostics')
    assert len(d)==306 and not d.duplicated(['branch','h','k','ticker']).any()
    assert d.sign.eq(np.sign(d.beta)).all()
    assert (d[['outer_p','outer_t','outer_v']]==0).all(axis=None)
    assert (d[['max_p','max_t','max_v']]<1.).all(axis=None)
    assert (d[['changed_t','changed_v','changed']].le(d.available,axis=0)).all(axis=None)
    assert d.query('k==63 and h==22 and sign==1').groupby('branch').size().tolist()==[9,9]


def test_coefficient_prefix_562():
    x = read('deep_562/COEF')
    early = read('early_562/COEF')
    assert len(x)==45*459 and len(early)==13*459
    assert x.groupby('cut').size().eq(459).all()
    pd.testing.assert_frame_equal(x.iloc[:len(early)],early,check_exact=True)
    assert not x.duplicated(['cut','h','ticker','k','model']).any()
    assert x.active.eq((x.eligible>=22)&x.c.gt(0.)).all()
    z = x.loc[x.active]
    assert z[z.k.eq(63)|z.model.eq('T')].prior.eq(0.).all()
    width = z.filter(regex=r'^b\d+$').notna().sum(axis=1)
    assert (width==(z.k.map({5:9,22:9,63:17})-(z.k.eq(63)&z.model.eq('V')).astype(int))).all()
