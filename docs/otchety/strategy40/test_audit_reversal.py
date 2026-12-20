import numpy as np
import pytest

from audit_reversal import rollup


def test_reversal_rollup():
    days = np.arange('2018-12-30','2019-01-03',dtype='datetime64[D]')
    entries = np.array([(0,2,1,-1_000_000), (2,4,2,1_100_000), (3,2,1,1_100_000)],
                       dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8')])
    result = rollup(entries, days)
    assert result['first'] == -1_000_000 and result['second'] == 2_200_000
    assert result['cents'] == 1_200_000 and result['no_top3'] == -1_000_000
    assert result['drawdown_pct'] == 0 and result['dd_start_pct'] == .1
    assert result['positive_pct'] == pytest.approx(150/17)
    with pytest.raises(ValueError):
        rollup(entries[[0,0]],days)
    entries['q'][0] = 0
    with pytest.raises(ValueError):
        rollup(entries,days)
