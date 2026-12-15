"""K564. Confirm rejection using only the two validation histories."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(file):
    return pd.read_csv(ROOT/f'{file}.csv',float_precision='round_trip')


def test_validation_and_control():
    v = read('early_561/validation')
    old = read('early_560/validation')
    keys = KEYS+['n','zeros','control','v0','names']
    pd.testing.assert_frame_equal(v[keys],old[keys],check_exact=True)
    v['prev'] = old.model
    v = v.merge(read('early_561/unbounded'),on=KEYS,validate='one_to_one')
    assert len(v)==162 and v.names.eq(17).all()
    assert not v.model.lt(v[['prev','control','v0','diagonal','loss']].min(axis=1)).any()
    assert v.groupby('branch').size().to_dict()=={'full':45,'T2019':117}
    assert v.groupby(['branch','block','h']).n.nunique().eq(1).all()


def test_personal_sign_and_common_support():
    d = read('early_561/diagnostics')
    assert len(d)==306 and not d.duplicated(['branch','h','ticker','k']).any()
    assert d.changed_v.gt(0.).all() and (d.available>=d.changed_v).all()
    assert d.sign.eq(np.sign(d.beta)).all()
    positive = d.sign.eq(d.k.map({5:-1,22:1,63:1}))
    g = d.assign(ok=positive).query('h==22').groupby(['branch','k']).sum(numeric_only=True)
    assert g.groupby('k').ok.min().lt(9).all()
    assert list(g.loc['full'].floor_p)==[300,132,173]
    assert list(g.loc['T2019'].floor_p)==[110,34,45]
    z = read('early_561/decomposition')
    np.testing.assert_allclose(z.personal+z.market,z.total,rtol=1.e-12,atol=1.e-14)
    v = z.query('h==22').pivot(index='branch',columns='rule',values='personal')
    assert v[['P5','P22','P63']].gt(v['I'],axis=0).all().all()


def test_early_models():
    a = read('early_561/COEF')
    assert len(a)==13*459
    assert a.groupby('cut').size().eq(459).all()
    assert not a.duplicated(['cut','h','ticker','k','model']).any()
    assert a.active.eq((a.eligible>=22)&a.c.gt(0.)).all()
    z = a[a.active]
    assert z.residual.ge(0.).all()
    width = z.filter(regex=r'^b\d+$').notna().sum(axis=1)
    assert (width==(z.k.map({5:18,22:15,63:17})-z.model.eq('V').astype(int))).all()


def test_all_cut_prefix_and_dimensions():
    x = read('deep_561/COEF')
    a = read('early_561/COEF')
    assert len(x)==45*459 and x.groupby('cut').size().eq(459).all()
    pd.testing.assert_frame_equal(x.iloc[:len(a)],a,check_exact=True)
    assert not x.duplicated(['cut','h','ticker','k','model']).any()
    z = x.loc[x.active]
    width = z.filter(regex=r'^b\d+$').notna().sum(axis=1)
    assert (width==(z.k.map({5:18,22:15,63:17})-z.model.eq('V').astype(int))).all()
