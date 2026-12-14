"""Cross-check unique forecast panels against independent replays."""
from pathlib import Path
import pandas as pd
import pytest


@pytest.mark.parametrize('n',range(516,552))
def test_unique_panels(n):
    base = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
    folder = 'g006/checks/k517' if n==517 else 'proverka'
    own = pd.read_csv(base/f'krug_{n}/COVERAGE.csv')
    audit = pd.read_csv(base/folder/("replay_547" if n==547 else ".")/f"NUMERICS_{n}.csv")
    key = ['period','h','k']
    own['k'] = own.pravilo.str.extract(r'_P(\d+)$')[0].astype(int)
    assert not own.duplicated(key).any()
    if n==547:
        # replay547 collects independent differences, then runs the full audit.
        # Both traversals must cover the exact same 27 panels, including errors.
        assert len(audit)==54
        left,right = [part.set_index(key,verify_integrity=True).sort_index()
                      for part in (audit.iloc[:27],audit.iloc[27:])]
        pd.testing.assert_frame_equal(left,right,check_exact=True)
        audit = audit.iloc[:27]
    assert set(audit.loc[audit.duplicated(key),'period'])<= {'T2019'}
    assert audit.groupby(key).n.nunique().max()==1
    panel = audit.drop_duplicates(key)
    pd.testing.assert_series_equal(own.set_index(key).n.sort_index(),panel.set_index(key).n.sort_index())
    assert len(panel)==27 and panel.n.sum()==752043
    assert audit.max_dforecast.max()<1.e-12


@pytest.mark.parametrize('n,failures',[(546,24),(547,18)])
def test_separate_independent_optimizer_and_replay(n,failures):
    folder = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
    raw = pd.read_csv(folder/f'INDEPENDENT_NUMERICS_{n}.csv')
    final = raw.loc[raw.col.str.startswith(f'H{n}_')]
    assert (final.col=='H'+str(n)+'_P'+final.k.astype(str)).all()
    assert final.exceed.sum()==0
    assert raw.loc[raw.col!='B','exceed'].sum()==0
    assert raw.loc[raw.col=='B','exceed'].sum()==failures
    keys = ['period','h','k']
    replay = pd.read_csv(folder/('replay_547' if n==547 else '.')/f'NUMERICS_{n}.csv')
    counts = replay.drop_duplicates(keys).set_index(keys).n.sort_index()
    for part in (final,raw.loc[raw.col=='B']):
        pd.testing.assert_series_equal(counts,part.set_index(keys).n.sort_index())
