import pytest
from .parallel import slices,collect,SCENARIOS


def test_disjoint_collectors_fail_closed():
    rows=[({name:name for name in s},'base' in s,{},'signature') for s in slices()]
    sc,b,spec=collect(rows[::-1])
    assert b and list(sc)==list(SCENARIOS)
    with pytest.raises(AssertionError):
        collect(rows[:-1])
    with pytest.raises(AssertionError):
        collect(rows+rows[-1:])
    rows[-1]=(*rows[-1][:3],'other')
    with pytest.raises(AssertionError):
        collect(rows)
