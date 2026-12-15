"""Recompute the admission rules from stored early cuts, without opening test labels."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(n,name,path='early'):
    return pd.read_csv(ROOT/f'{path}_{n}/{name}.csv',float_precision='round_trip')


@pytest.mark.parametrize('n,size',[(558,459),(559,510)])
def test_shared_prefix_and_calendars(n,size):
    a,b = (read(n,'COEF',folder) for folder in ('early','deep'))
    assert len(a)==13*size and len(b)==45*size
    pd.testing.assert_frame_equal(a,b.iloc[:len(a)],check_exact=True)
    assert not b.duplicated(['cut','h','ticker','k','model']).any()
    assert b.groupby('cut').size().eq(size).all()
    assert b.n.ge(22).all()
    assert b.groupby(['cut','ticker','h'])[['n','c','d']].nunique().eq(1).all().all()
    if n==558:
        bound = 1.98*(b.c+b['model'].eq('T')*b.d)
        assert b.beta.abs().le(bound).all()
        grad = b.H*b.beta-b.G+22/12*(b.beta-b.parent)
        err = b.beta-np.clip(b.beta-grad,-bound,bound)
        assert err.abs().max()<1.e-9
        assert a.limited.sum()==1823 and not a[a.h.eq(22)].limited.any()
    else:
        z = b.filter(regex=r'^b\d+$')
        assert b.active.all() and b.residual.ge(0.).all()
        assert z.notna().sum(axis=1).eq(b.k.map({5:9,22:8,63:13})-b.model.eq('V').astype(int)).all()
        assert b.q.between(0.,1.,inclusive='neither').all()


def test_no_admission():
    for n in (558,559):
        v = read(n,'validation').merge(read(n,'unbounded'),on=KEYS,validate='one_to_one')
        inner = v.block.str.len().gt(4)
        assert len(v)==162 and inner.sum()==144
        controls = ['control','v0','diagonal','loss']
        if n==558:
            assert not v.model.lt(v[controls].min(axis=1)).any()
            long = v[v.h.eq(22)&~inner]
            assert len(long)==6 and (long.model-long.v0).abs().max()<5.e-9
            previous = v
        else:
            pd.testing.assert_frame_equal(v[KEYS+['n','zeros','control','v0']],
                                          previous[KEYS+['n','zeros','control','v0']],check_exact=True)
            v['prev'] = previous.model
            run = read(n,'run').rename(columns={'loss':'run'})
            assert len(run)==54 and run.k.eq(22).all()
            v = v.merge(run,how='left',on=KEYS,validate='one_to_one')
            win = v.model.lt(v[controls+['prev','run']].min(axis=1))
            tally = v[inner&win].groupby(['branch','h','k']).size()
            assert tally.max()==2


def test_separate_probability_and_scale():
    a,b = read(559,'probability'),read(559,'bins')
    assert len(a)==306 and len(b)==90
    assert a.inactive.eq(0).all() and (a.false_n<=a.false).all() and (a.false<=a.raised).all()
    key = ['branch','h','k']
    ga,gb = a.groupby(key),b.groupby(key)
    pd.testing.assert_frame_equal(ga[['n','hits']].sum(),gb[['n','hits']].sum(),check_exact=True)
    np.testing.assert_allclose((a.p*a.n).groupby([a[x] for x in key]).sum(),gb.sum_p.sum(),
                               rtol=1.e-13,atol=1.e-14)
    assert (ga.brier_p.mean()>ga.brier_q.mean()).all()
    assert (ga.brier_p.mean()<ga.brier_v.mean()).sum()==5
    totals = ga[['hits','n','false_loss']].sum()
    assert totals.loc['full',22].hits.eq(3325).all()
    assert totals.loc['T2019',22].hits.eq(3243).all()
    assert totals.loc['full',22].false_loss.gt(0.).all()
    assert totals.loc['T2019',22].false_loss.lt(0.).all()
