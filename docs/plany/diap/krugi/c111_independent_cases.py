"""Explicit generated phase1 fixtures; no market/label loaders or author calls."""
from datetime import datetime, timedelta
from fractions import Fraction
from c111_independent_models import Forecast

TICKERS = tuple(f'T{i:02}' for i in range(17))


def rows(n=1000, strategy='S5', start=datetime(2014, 1, 1), varied=True):
    result = []
    for i in range(n):
        signal = start+timedelta(days=i//17, hours=12)
        active = i % 9 if varied else 2
        win = i % (active+1) if varied else 2
        result.append(dict(strategy=strategy, ticker=TICKERS[i % 17],
            sample_id=f'{strategy}|{signal.isoformat()}|{TICKERS[i % 17]}',
            signal_time=signal, label_end=(signal+timedelta(days=2)).replace(hour=0),
            defined=True, cell=((i//2) % 2, i % 2) if varied else (0, 0),
            W=win, A=active, Yticks=(2**90)*(i % 7-3)+200001 if varied else 200001))
    return result


def toy(case):
    laws = {
        1: (5, 10, ((4, 4, Fraction(2, 5)), (0, 2, Fraction(3, 5)))),
        2: (5, 10, ((3, 4, Fraction(3, 5)), (0, 4, Fraction(2, 5)))),
        3: (10, 20, ((2, 2, Fraction(16, 25)), (0, 4, Fraction(9, 25)))),
        4: (14, 20, ((2, 2, Fraction(2, 5)), (2, 4, Fraction(3, 5)))),
    }
    w, a, states = laws[case]
    return Forecast(states, Fraction(200001)), w, a
