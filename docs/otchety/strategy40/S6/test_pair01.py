"""Agree on the 86 predeclared synthetic cases, including zero as a numerical vote."""
import math
import author01
import peer01


def test_synthetic_roles():
    a, b = author01.oracle_results(), peer01.oracle_results()
    assert a.keys() == b.keys() and len(a) == 86
    assert a['ref.cancel_vote'] == b['ref.cancel_vote'] == 0
    for name in a:
        assert isinstance(a[name], bool) == isinstance(b[name], bool), name
        assert math.isclose(a[name], b[name], abs_tol=1e-12, rel_tol=0), name
