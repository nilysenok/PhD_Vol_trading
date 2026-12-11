"""Known positional index alias only; existing access tests stay unchanged."""
import pytest
from test_date_probe_access import probe,PoisonMM
HEADER=b'Unnamed: 0,trading_ret,total_ret,excess_ret\n'


def test_accepted_legacy_index_alias_with_bounded_date(probe):
    data=HEADER+b'2025-12-30,SECRET_1,SECRET_2,SECRET_3\n'
    mm=PoisonMM(data,numeric=[(len(HEADER)+11,len(data)-1)])
    try:got=probe.scan_dates(mm,len(data))
    except probe.StopProbe as error:
        raise AssertionError('accepted positional legacy index alias was rejected') from error
    assert got['status']=='BOUNDED' and got['rows']==1
    assert got['first_date']==got['last_date']=='2025-12-30'
    assert 'SECRET' not in repr(got)


def test_legacy_alias_future_date_stops_before_poison_payload(probe):
    data=HEADER+b'2026-03-02,POISON_FUTURE_VALUES_999\n'
    mm=PoisonMM(data,forbidden=[(len(HEADER)+11,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='STOP_FUTURE_DATE'
    assert caught.value.details['first_future_date']=='2026-03-02'
    assert caught.value.details['accepted_rows']==0


def test_similar_but_unknown_index_label_remains_rejected(probe):
    header=b'Unnamed: O,trading_ret,total_ret,excess_ret\n'
    data=header+b'2026-03-02,POISON_UNKNOWN_HEADER\n'
    mm=PoisonMM(data,forbidden=[(len(header)+11,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='UNKNOWN'
