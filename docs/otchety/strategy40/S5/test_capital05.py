from fractions import Fraction as Q

import pandas as pd
import pytest

from capital05_money import FEE, X, cash
from r05_adapter import bind
from r05_check import AUX_SHA, pins1734


def test_receipt_only():
    assert pins1734() == dict(inputs=AUX_SHA, manifest=AUX_SHA)


def test_wrong_receipt(monkeypatch):
    monkeypatch.setattr('r05_check.RECEIPT', '0'*64)
    with pytest.raises(ValueError, match='SHA mismatch'):
        pins1734()


def roundtrip():
    return pd.DataFrame(dict(ticker=['A','A','B'],
                             vhod=pd.to_datetime(['2015-01-05 11:00','2015-01-05 18:20','2015-01-05 18:20']),
                             vyhod=pd.to_datetime(['2015-01-05 12:00','2015-01-06 10:30','2015-01-06 10:30']),
                             cena_vhoda=100., cena_vyhoda=100.))


def test_cash():
    assert X*(1+FEE) == 1
    result = cash(roundtrip())
    assert result.buy.tolist() == [True, False, True]
    assert list(map(Q, result.deficit)) == [0, Q(2,2001), 0]
    assert list(map(Q, result.after)) == [Q(1999,2001)]*3


def test_same_stamp_blocks_simple_netting():
    trades = roundtrip()
    trades.loc[1, 'vhod'] = trades.vyhod.iat[0]
    with pytest.raises(ValueError, match='separate closed intervals'):
        cash(trades)


@pytest.mark.parametrize('count, expected', [(10,1),(30,2),(50,2),(51,3)])
def test_rank_ties(count, expected):
    bind()
    from c104_book import best5_tables as direct
    from c107_independent_book import best5_tables as independent
    symbols = [f'T{i:02}' for i in reversed(range(count))]
    trades = pd.DataFrame(dict(ticker=symbols, vhod=pd.Timestamp('2016-01-05 11:00'),
                               vyhod=pd.Timestamp('2016-01-06 12:00'), rezultat=.1,
                               trade_id=range(count)))
    days = pd.DataFrame(dict(ticker=symbols, den=pd.Timestamp('2016-01-06'), net=.25))
    for fn in (direct, independent):
        t = fn(days, trades)
        assert t['best5_selected'].ticker.tolist() == sorted(symbols)[:expected]
        assert list(t['best5_reduced_days'].net) == [.25]*(count-expected)+[.15]*expected
