import pytest
from audit_timing293 import split_order


def day():
    return dict(day=10,buy=10,sell=224,j=2,o=100,x=110,q=100,net=98950)


def evening(d=10):
    return dict(day=d,buy=46,sell=56,j=2,o=95,x=105)


def test_same_day_marks_once():
    assert split_order(day(),[evening()],0)==('0',(-50500,100000,49450))


def test_evening_outlasts_day():
    u = dict(evening(13),sell=278)
    assert split_order(day(),[u],0)==('3',(-50500,149450,0))


@pytest.mark.parametrize('trade', [evening(14),dict(evening(),j=3),
                                    dict(evening(9),sell=64),dict(evening(14),buy=8)])
def test_apart(trade):
    assert split_order(day(),[trade],0)==('alone',(98950,0,0))


@pytest.mark.parametrize('trades',[[evening(10),evening(12)],[dict(evening(9),sell=278)],
                                   [dict(evening(),sell=224)]])
def test_bad_bounds(trades):
    with pytest.raises(ValueError):
        split_order(day(),trades,0)


def test_bad_net():
    with pytest.raises(ValueError,match='cash identity'):
        split_order(dict(day(),net=98949),[evening()],0)
