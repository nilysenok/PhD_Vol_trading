"""Reconcile new gates on the development folds without looking at test forecasts."""
import csv
from pathlib import Path
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
KEYS = ['branch','block','h','k']


def read(n,name='validation'):
    return pd.read_csv(ROOT/f'early_{n}/{name}.csv',float_precision='round_trip')


@pytest.mark.parametrize('n',range(540,544))
def test_no_admission(n):
    v = read(n).set_index(KEYS).sort_index()
    assert v.index.is_unique and len(v)==162
    for branch,year in [('full',2016),('T2019',2018)]:
        expected = [str(x) for x in pd.period_range('2015Q1',f'{year-1}Q4',freq='Q')]
        b = v.loc[branch].reset_index()
        assert set(b.block)==set(expected+[str(year)])
        assert b.groupby('block').size().eq(9).all() and b.names.eq(17).all()
    # A necessary condition for all four gates. A failure remains a failure
    # after adding the annual, decomposition, coverage and probability tests.
    opponents = v[['control','diagonal']].copy()
    if n==540:
        opponents['previous'] = read(539).set_index(KEYS).model
    if n==543:
        prior = read(541).set_index(KEYS)
        pd.testing.assert_frame_equal(opponents,prior.sort_index()[opponents.columns],
                                      check_exact=True)
        opponents['previous'] = prior.xs(5,level='k').model.reindex(v.index.droplevel('k')).to_numpy()
    assert not opponents.isna().any(axis=None)
    inner = v.index.get_level_values('block').str.contains('Q')
    gap = v.model-opponents.min(axis=1)
    # Give every near tie to the new procedure, to rule out changes to
    # the rejection under arithmetic differences. This never grants a pass.
    wins = (gap[inner]<=1.e-12).groupby(['h','k','branch']).mean().unstack()
    assert (wins.min(axis=1)<(.5 if n==540 else .75)).all()


def test_extra_counts():
    for n,total in [(539,18),(540,12)]:
        a = read(n,'registry')
        assert a.attempt.sum()==total and not a[['full','test2019']].to_numpy().any()
    extra = read(541,'placebo')
    assert len(extra)==42 and extra.variant.ne('D').sum()==24
    signs = pd.read_csv(ROOT/'precision_541/signs.csv',float_precision='round_trip')
    keys = ['branch','h','k','variant','ticker']
    assert len(signs)==714 and not signs.duplicated(keys).any()
    assert signs.win.eq(signs.delta<0).all()
    assert signs.old_win.eq(signs.rounded<0).all()
    assert signs.old_win.ne(signs.win).sum()==43
    changes = signs.groupby(keys[:-1])[['win','old_win']].sum()
    assert changes.old_win.ne(changes.win).sum()==18
    assert changes.xs(22,level='k').win.max()==5
    with (ROOT/'precision_543/calls.csv').open() as f:
        assert list(csv.reader(f))[1:]==[['10185','0','0']]
