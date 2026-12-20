import numpy as np
import pytest

from audit_reversal import rollup, calendar_breakdown


def test_current_and_carried_intersections_count_zero_cash_days():
    rows = np.array([(1,2,1,100,54,30),(3,3,1,0,1,0)],
                    dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8'),
                           ('sell','i2'),('next_net','i8')])
    ref = np.array([3.,0.,0.,-5.,0.])
    use = np.array([0.,0.,.1,.3,0.])
    assert calendar_breakdown(rows,ref,use)==dict(
        dates=2,net=.30,bi=-5.,additional=1,outside=.70,bi_only=3.,empty=1)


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


def test_overnight_crosses_sample_boundary():
    days = np.arange('2018-12-30','2019-01-03',dtype='datetime64[D]')
    rows = np.array([(1,2,1,-1_000_000,62,-2_000_000), (2,1,7,0,62,0)],
                    dtype=[('day','i4'),('j','i4'),('q','i4'),('net','i8'),
                           ('sell','i2'),('next_net','i8')])
    out = rollup(rows,days)
    assert (out['first'],out['second'],out['cents']) == (1_000_000,-2_000_000,-1_000_000)
    assert out['carry'] == 2 and out['positive_pct'] == pytest.approx(50/17)
    assert out['drawdown_pct'] == out['portfolio_dd_pct'] == .2
    with pytest.raises(ValueError,match='interval'):
        rollup(rows,days[:-1])
    rows['j'][1] = 2
    with pytest.raises(ValueError,match='interval'):
        rollup(rows,days)
    rows['sell'][0] = 51
    with pytest.raises(ValueError,match='unmatched'):
        rollup(rows,days)
