"""K560. Independent structural checks on registered support, priors and controls."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'


def read(name, part='early'):
    return pd.read_csv(ROOT/f'{part}_557/{name}.csv',float_precision='round_trip')


def test_optima_and_prefixes():
    full = read('COEF','deep')
    assert set(full.model)=={'U','J','V5','P5','V22','P22','V63','P63'}
    assert not full.duplicated(['cut','ticker','h','model']).any()
    assert len(full)==45*17*3*8 and full.groupby('cut').size().eq(408).all()
    pd.testing.assert_frame_equal(full.head(5304),read('COEF'),check_exact=True)
    assert full.n.ge(22).all() and full.pg.between(0.,1.e-9).all()
    beta = full.filter(regex=r'^b\d+$')
    length = dict(U=27,J=29,P5=28,V5=28,P22=30,V22=30,P63=33,V63=32)
    assert beta.notna().sum(axis=1).eq(full.model.map(length)).all()
    assert beta.abs().max().max()<=1.


def test_control_losses():
    keys = ['branch','block','h']
    v = read('validation').merge(read('unbounded'),on=keys+['k'],validate='one_to_one')
    assert len(v)==162
    p22 = v.loc[v.k.eq(22),keys+['model']].rename(columns={'model':'p22'})
    v = v.merge(p22,on=keys,validate='many_to_one')
    wins = v.model<v[['loss','diagonal','control']].min(axis=1)
    wins &= v.k.eq(5)|(v.model<v.v0)
    wins &= v.k.ne(63)|(v.model<v.p22)
    inner = v.block.str.len().eq(6)
    count = v[inner].assign(win=wins[inner]).groupby(['branch','h','k']).win.agg(['sum','size'])
    assert count.loc['full']['size'].eq(4).all() and count.loc['T2019']['size'].eq(12).all()
    assert count.loc['full']['sum'].max()==1 and count.loc['T2019']['sum'].max()==3
    assert v.loc[wins&~inner,['block','h','k']].values.tolist()==[['2018',1,5],['2018',1,22]]


def test_calendar_support():
    t = read('calendar')
    assert len(t)==102 and t.groupby(['branch','h']).ticker.nunique().eq(17).all()
    assert t.false.between(0,t.n-t.hits).all()
    h = t[t.h.eq(22)]
    assert h[['qx','px']].eq(0).all().all()
    assert t[t.h.lt(22)][['qx','px']].gt(0).all().all()
    s = h.groupby('branch')[['brier_p','brier_q','brier_f0']].mean()
    assert s.brier_p.lt(s[['brier_q','brier_f0']].min(axis=1)).all()
    m = read('mechanism')
    assert len(m)==72 and not m.duplicated(['branch','h','month']).any()
    assert m.loc[m.h.eq(22),['uc','ec','reverse']].isna().all().all()
    short = m[m.h.lt(22)].groupby(['branch','h'])
    assert short.uc.count().tolist()==[11,11,12,12]
    assert short.uc.mean().gt(0).all()
    for col in ['ec','reverse']:
        v = short[col].mean()
        assert v.loc['full'].gt(0).all() and v.loc['T2019'].lt(0).all()
