"""Negative and equality cases for saved-aggregate checks, using invented rows only."""
import pytest
from check_totals import D,integer,greater,one,matching,total,sign,PRIMARY,PAIRS,EXTRA,CONDITIONAL,TICKERS
from fractions import Fraction


@pytest.mark.parametrize("bad",["", "0.1","1.99","-1","null","NaN","Inf","Infinity","-Infinity","129"])
def test_integer(bad):
    with pytest.raises((ValueError,ArithmeticError)):
        integer(bad,0,128)


@pytest.mark.parametrize("value",["0","1.0","128.0","1.2800e2"])
def test_count(value):
    assert integer(value,0,128)==int(D(value))


@pytest.mark.parametrize("x",[-2,-1,0,1,2])
@pytest.mark.parametrize("y",[-2,-1,0,1,2])
def test_greater(x,y):
    assert greater((x,4),(y,16))==(D(x)/2>D(y)/4)
    assert not greater((x,4),(2*x,16))
    assert greater((x,4),(0,0))==(x>0)
    assert greater((0,0),(x,4))==(x<0)


def test_keys():
    data=[dict(a="A",control="AD",b="0.001"),dict(a="A",control="Z",b="-0.001")]
    assert total(data,"b")==0 and D(one(data,a="A",control="Z")["b"])<0
    with pytest.raises(ValueError):
        one(data,a="A")
    assert len(set(TICKERS))==17
    assert len(set(PAIRS))==31 and len(set(EXTRA+PAIRS))==43
    assert len(set(CONDITIONAL)&set(PAIRS))==12


def test_index_rebuilt():
    from check_totals import Index
    rows=[dict(path="C",n="1"),dict(path="C",n="2")]
    assert len(matching(Index(rows),path="C"))==2
    rows[0]["path"]="B"
    assert one(Index(rows),path="C",n=2)==rows[1]
    with pytest.raises(ValueError):
        one(Index(rows),n="3")
