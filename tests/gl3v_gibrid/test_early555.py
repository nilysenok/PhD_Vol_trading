"""K558. Admission and separation of the two periods."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'


def read(name, part='early'):
    return pd.read_csv(ROOT/f'{part}_555/{name}.csv',float_precision='round_trip')


def test_optima_and_prefixes():
    full = read('COEF','deep')
    assert set(full.model)=={'U','J','V5','P5','V22','P22','V63','P63'}
    assert not full.duplicated(['cut','ticker','h','model']).any()
    assert len(full)==45*17*3*8 and full.groupby('cut').size().eq(408).all()
    pd.testing.assert_frame_equal(full.head(5304),read('COEF'),check_exact=True)
    assert full.n.ge(22).all() and full.pg.between(0.,1.e-9).all()
    b = full.filter(regex=r'^b\d+$')
    assert b.notna().sum(axis=1).eq(19-full.model.isin(['J','P5','V5']).astype(int)
                                  -2*full.model.eq('U').astype(int)).all()
    assert b.abs().max().max()<=1.


def test_admission():
    key = ['branch','h','k']
    v = read('validation').merge(read('unbounded'),on=key+['block'],validate='one_to_one')
    assert len(v)==162
    wins = v.model<v[['loss','diagonal','control','v0']].min(axis=1)
    inner = v.block.str.len().eq(6)
    count = v[inner].assign(win=wins[inner]).groupby(key).win.agg(['sum','size'])
    assert count.loc['full']['size'].eq(4).all() and count.loc['T2019']['size'].eq(12).all()
    assert count.loc['full']['sum'].max()==0 and count.loc['T2019']['sum'].max()==2
    table = read('decomposition').pivot(index=['branch','h'],columns='rule',values='personal')
    for b in ['full','T2019']:
        p = table.loc[(b,22)]
        assert (p[['P5','P22','P63']]>p.I).all()
        assert table.loc[(b,1),'P5'] < table.loc[(b,1),'I']


def test_mask():
    cols = ['branch','h','ticker']
    p = read('pair')
    assert not p.duplicated(cols).any() and len(p)==102
    assert (p.active==p.grid).all() and (p.active==p.both).all()
    assert p.mean_slots.between(2,50).all() and (p.complete<=p.active).all()
    v = p.merge(read('diagnostics'),on=cols,validate='one_to_many')
    assert len(v)==306 and (v.active==v.available).all()
    assert v.changed.between(1,v.available).all()
    g = p[p.h.eq(22)].groupby('branch').active.sum()
    assert g.to_dict()=={'full':2839,'T2019':2788}
