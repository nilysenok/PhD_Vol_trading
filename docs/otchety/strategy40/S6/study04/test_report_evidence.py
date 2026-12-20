"""Artificial cash traces only."""
from decimal import Decimal as D
import pytest
from report_evidence import segments,earned,remaining


def setup_example():
    r=dict(path="E_A",hold=".1",delay="-.05",dividends=".001",commission=".001")
    return dict(time=[dict(r,session="NIGHT"),dict(r,session="DAY",delay="-.02")],
                days=[dict(p="E_A",field="all",net=".13")])


def test_values():
    d,n=segments(setup_example(),"E_A")
    assert earned(d)==D(".08") and earned(n)==D(".05")


@pytest.mark.parametrize("k,v",[("session","C"),("hold","0.01"),("commission","0")])
def test_bad_value(k,v):
    items=setup_example()
    items["time"][0][k]=v
    with pytest.raises(ValueError):
        segments(items,"E_A")


def bands():
    return [dict(field="move",n="10",spare="3",positive="6",opened_through="1",known="4"),
            *[dict(field="fee_band",key=k,n=n) for k,n in zip(("through","thin","spare"),("1","3","6"))]]


def test_fee():
    assert remaining(bands())==[1,3,6]
    assert remaining([])==[0,0,0]


@pytest.mark.parametrize("k,v",[("n",9),("opened_through",2),("positive",3),("known",2),("spare",5)])
def test_bad_distance(k,v):
    rows=bands()
    rows[0][k]=str(v)
    with pytest.raises(ValueError):
        remaining(rows)
