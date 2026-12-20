"""Exercise each exposure path and the rejection condition without using any panel."""
import pytest

from audit_peak192 import check_peak


def sample():
    cases = 'main entry exit both main_double_fee both_double_fee close next'.split()
    return dict(daily_capital_peak=dict.fromkeys(cases, 1.0), fail=[])


@pytest.mark.parametrize('case', list(sample()['daily_capital_peak']))
def test_rejection_matches_every_reported_peak(case):
    row = sample()
    row['daily_capital_peak'][case] += 5e-13
    assert check_peak(row) == []
    row['daily_capital_peak'][case] = 191/189
    with pytest.raises(ValueError, match='decision'):
        check_peak(row)
    row['fail'].append('daily_capital')
    assert check_peak(row) == [case]
    del row['daily_capital_peak'][case]
    with pytest.raises(ValueError, match='coverage'):
        check_peak(row)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1])
def test_bad_capital(value):
    row = sample()
    row['daily_capital_peak']['main'] = value
    with pytest.raises(ValueError, match='coverage'):
        check_peak(row)


def test_diagnostic_pair():
    row = sample()
    row['fail'] = ['K0_bootstrap', 'daily_capital']
    with pytest.raises(ValueError, match='decision'):
        check_peak(row)
    row['daily_capital_peak'].update(close=191/189, next=191/189)
    assert check_peak(row) == ['close', 'next']
