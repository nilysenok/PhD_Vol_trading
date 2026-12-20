"""Cross-check externally specified projections of the independent books."""
import math
import author05
import peer05


def test_common_cases():
    a, b = author05.oracle_results(), peer05.oracle_results()
    cases = {k for k in b if k.startswith('F') and isinstance(b[k], list)}
    names = {'F07tl':'F07tlate', 'F10r':'F10early'}
    assert len(cases) >= 30
    for key in sorted(cases):
        assert a[names.get(key, key)] == b[key], key
    for key in ('W00','W20','W50','WO'):
        assert a[key] == b[key]['selected'], key
    for key in ('F01_AI','F01_A','F04_B','F09c_A'):
        assert math.isclose(a[key+'_net'], b[key+'_net_cash'], abs_tol=1e-12, rel_tol=0), key
    assert b['F11']
