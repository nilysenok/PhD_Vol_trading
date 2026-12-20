from fractions import Fraction as Q
from itertools import product
import pytest

from turnover_range import interval, combined, known


def test_reachable_extremes():
    for n in range(1,9):
        groups={}
        for tape in product((1,2,3),repeat=n):
            group=tape[0],max(tape),min(tape),tape[-1]
            groups.setdefault(group,set()).add(sum(tape))
        for key,amounts in groups.items():
            b=interval(*key,n)
            assert (b.minimum,b.maximum)==(min(amounts),max(amounts))
            assert all(b.above(p)==(True if p*n>max(amounts) else
                                    False if p*n<=min(amounts) else None)
                       for p in (1,2,3,Q(5,2)))


def test_tapes():
    b=interval(100,102,98,100,8)
    assert b.vwap()==(99,101)
    assert b.above(100) is None and b.above(101) is None
    assert b.above(99) is False and b.above(102) is True
    assert known(b,792)==99 and known(b,808)==101
    assert interval(100,102,98,100,8,False).vwap()==(98,102)
    assert combined([b,interval(103,103,103,103,8)]).vwap()==(101,102)
    with pytest.raises(ValueError):
        known(b,791)


@pytest.mark.parametrize('bad',[(1,2,1,1,2),(2,3,1,2,3),(4,3,1,2,4),(1,3,1,4,4),
                                (1,1,1,1,False),(1,2,1,2,5.1),(1,2,1,2,0)])
def test_bad(bad):
    with pytest.raises(ValueError):
        interval(*bad)
