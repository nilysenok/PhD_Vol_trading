"""Cross-check unique forecast panels against independent replays."""
from pathlib import Path
import pandas as pd
import pytest


@pytest.mark.parametrize('n',range(516,564))
def test_unique_panels(n):
    base = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
    folder = 'g006/checks/k517' if n==517 else 'proverka'
    own = pd.read_csv(base/f'krug_{n}/COVERAGE.csv')
    audit = pd.read_csv(base/folder/("replay_547" if n==547 else ".")/f"NUMERICS_{n}.csv")
    key = ['period','h','k']
    own['k'] = own.pravilo.str.extract(r'_P(\d+)$')[0].astype(int)
    assert not own.duplicated(key).any()
    if n in (547,554):
        # Replay collects independent differences, then runs the full audit.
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


def test_554_retains_intermediate_failures():
    folder = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
    raw = pd.read_csv(folder/'NUMERICS_INDEPENDENT_554.csv')
    excess = pd.read_csv(folder/'EXCEED_INDEPENDENT_554.csv')
    replay = pd.read_csv(folder/'NUMERICS_REPLAY_554.csv')
    assert set(excess.col)=={'B'} and (excess.delta>excess.limit).all()
    assert excess.groupby('period').size().to_dict()=={'full':125,'extended':125,'T2019':72}
    assert raw.n.sum()==752043 and len(raw)==27
    assert raw.max_dforecast.max()<1.e-14
    keys = ['period','h','k']
    pd.testing.assert_series_equal(raw.set_index(keys).n.sort_index(),replay.set_index(keys).n.sort_index())
    assert replay.max_dB.max()<1.e-14


def test_555_duplicate_verifier_calls():
    folder = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
    raw = pd.read_csv(folder/'NUMERICS_RAW_555.csv')
    independent = folder/'NUMERICS_INDEPENDENT_555.csv'
    keys = ['period','h','k']
    assert len(raw)==54 and raw.groupby(keys).size().eq(2).all()
    assert (folder/'NUMERICS_555.csv').read_bytes()==independent.read_bytes()
    pd.testing.assert_frame_equal(raw.drop_duplicates().reset_index(drop=True),
                                  pd.read_csv(independent),check_exact=True)


def test_556_verified_parameters():
    folder = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
    raw = pd.read_csv(folder/'NUMERICS_INDEPENDENT_556.csv')
    excess = pd.read_csv(folder/'EXCEED_INDEPENDENT_556.csv')
    replay = pd.read_csv(folder/'NUMERICS_REPLAY_556.csv')
    assert set(excess.col)=={'B'} and (excess.delta>excess.limit).all()
    assert set(excess.date)=={'2017-04-24'} and set(excess.ticker)=={'VTBR'}
    assert set(excess.h)=={1} and set(excess.k)=={5,22}
    assert excess.groupby('period').size().to_dict()=={'full':2,'extended':2}
    assert len(raw)==27 and raw.n.sum()==752043 and raw.max_dforecast.max()<1.e-14
    keys = ['period','h','k']
    pd.testing.assert_series_equal(raw.set_index(keys).n.sort_index(),replay.set_index(keys).n.sort_index())
    assert replay.max_dB.max()<1.e-14


@pytest.mark.parametrize('n', [558,559,560])
def test_review_duplicates(n):
    folder = Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
    raw = pd.read_csv(folder/f'NUMERICS_RAW_{n}.csv')
    final = folder/f'NUMERICS_{n}.csv'
    assert final.read_bytes()==(folder/f'NUMERICS_INDEPENDENT_{n}.csv').read_bytes()
    keys = ['period','h','k']
    assert len(raw)==54 and raw.groupby(keys).size().eq(2).all()
    pd.testing.assert_frame_equal(raw.drop_duplicates().set_index(keys).sort_index(),
                                  pd.read_csv(final).set_index(keys).sort_index(),check_exact=True)
