import pytest
from own import better,efficiency


def row(x,load):
    return {"R":dict(load=str(load),xs=str(x))}


@pytest.mark.parametrize("x,y,result",[(3,4,False),(1,1,False),(3,2,True),(-1,4,False)])
def test_ratio(x,y,result):
    assert better(row(x,y),row(2,2),"R")==result


def test_empty_load():
    with pytest.raises(ValueError):
        efficiency(row(3,0),"R")
