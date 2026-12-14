"""K559. Independent structural checks on registered support, priors and controls."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'


def read(name, part='early'):
    return pd.read_csv(ROOT/f'{part}_556/{name}.csv',float_precision='round_trip')


def test_optima_and_prefixes():
    full = read('COEF','deep')
    assert set(full.model)=={'U','J','V5','P5','V22','P22','V63','P63'}
    assert not full.duplicated(['cut','ticker','h','model']).any()
    assert len(full)==45*17*3*8 and full.groupby('cut').size().eq(408).all()
    pd.testing.assert_frame_equal(full.head(5304),read('COEF'),check_exact=True)
    assert full.n.ge(22).all() and full.pg.between(0.,1.e-9).all()
    beta = full.filter(regex=r'^b\d+$')
    assert beta.notna().sum(axis=1).eq(41+full.model.isin(['P22','V22']).astype(int)
                                      -full.model.eq('U').astype(int)).all()
    assert beta.abs().max().max()<=1.
    assert full.c.between(0.,1.).all()
    key = ['cut','h','ticker']
    assert full.groupby(key).c.nunique().eq(1).all()
    assert full[~full.model.isin(['P63','V63'])].m.eq(0.).all()
    p,v = [full[full.model.eq(k)].set_index(key) for k in ('P63','V63')]
    same = p.m.eq(v.m)
    assert same.any() and (~same).any()
    pd.testing.assert_frame_equal(p.loc[same,beta.columns],v.loc[same,beta.columns],check_exact=True)


def test_control_losses():
    v = read('validation').merge(read('unbounded'),on=['branch','block','h','k'],validate='one_to_one')
    assert len(v)==162
    wins = v.model<v[['loss','diagonal','control','v0']].min(axis=1)
    inner = v.block.str.len().eq(6)
    count = v[inner].assign(win=wins[inner]).groupby(['branch','h','k']).win.agg(['sum','size'])
    assert count.loc['full']['size'].eq(4).all() and count.loc['T2019']['size'].eq(12).all()
    assert count.loc['full']['sum'].max()==0 and count.loc['T2019']['sum'].max()==2
    assert v.loc[wins&~inner,['block','h','k']].values.tolist()==[['2018',1,5]]
    assert v.loc[~inner&v.k.eq(22),'model'].gt(v.loc[~inner&v.k.eq(22),'loss']).all()


def test_support_and_centres():
    s = read('stability')
    k = ['branch','h','ticker']
    a = pd.read_csv(ROOT/'early_555/pair.csv')
    joint = s.merge(a,on=k,validate='one_to_one')
    assert len(joint)==102 and joint.active_x.eq(joint.active_y).all()
    assert s.close.between(4,8).all() and s.donors.eq(16).all()
    assert s.mean_r.between(0.,1.).all() and s.mean_blocks.between(0.,1.).all()
    c = read('COEF')
    for b,y in [('full',2016),('T2019',2018)]:
        sub = c[c.cut.eq(f'{y}-01-01')]
        v = sub[sub.model.eq('P5')]
        mean = (v.groupby('h').b40.transform('sum')-v.b40)/16
        np.testing.assert_allclose(mean,s[s.branch.eq(b)].v63,atol=1.e-15)
