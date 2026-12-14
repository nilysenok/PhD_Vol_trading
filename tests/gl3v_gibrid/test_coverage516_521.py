"""Cross-check unique forecast panels against independent replays."""
from pathlib import Path
import pandas as pd
import pytest


@pytest.mark.parametrize('n',range(516,528))
def test_unique_panels(n):
    base = Path(__file__).resolve().parents[2]/'docs/plany/gibrid'
    folder = 'g006/checks/k517' if n==517 else 'proverka'
    own = pd.read_csv(base/f'krug_{n}/COVERAGE.csv')
    audit = pd.read_csv(base/folder/f'NUMERICS_{n}.csv')
    key = ['period','h','k']
    own['k'] = own.pravilo.str.extract(r'_P(\d+)$')[0].astype(int)
    assert not own.duplicated(key).any()
    assert set(audit.loc[audit.duplicated(key),'period'])<= {'T2019'}
    assert audit.groupby(key).n.nunique().max()==1
    panel = audit.drop_duplicates(key)
    pd.testing.assert_series_equal(own.set_index(key).n.sort_index(),panel.set_index(key).n.sort_index())
    assert len(panel)==27 and panel.n.sum()==752043
    assert audit.max_dforecast.max()<1.e-12
