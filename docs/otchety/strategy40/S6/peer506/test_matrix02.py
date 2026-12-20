"""No fixture reads. Test both sides and rounding on hand-built rows."""
import json
import math
from fractions import Fraction as Q

import pytest
from matrix02 import NONE, SIZE, normalized, reconcile


def example(empty=False):
    support=dict(book="x",part="R1",weight=0 if empty else 2,**dict.fromkeys(NONE))
    if not empty:
        support["means"]=json.dumps([["1/8"],["-1/4"]])
    shapes=[dict(book="x",part="R1",side=i,weighted=True,mass=support["weight"],
                 net_mass=support["weight"],net=None if empty else float(q*SIZE))
            for i,q in enumerate([Q(1,8),-Q(1,4)])]
    return dict(support=[support],shapes=shapes)


def test_weight():
    assert SIZE == Q(float(Q(2000,2001))) != Q(2000,2001)
    net=-0.0009995002498750594
    expected=Q(-1880627581727504875,1880627581727510519808)
    exact,err=reconcile(net,136,expected)
    assert exact==Q(net)/SIZE and err==abs(exact-expected)
    assert abs(exact-expected)<abs(Q(net)-expected)


@pytest.mark.parametrize("empty",[True,False])
def test_valid(empty):
    sample=example(empty)
    fix,err,n=normalized(sample)
    assert n==2 and err==0
    assert fix["shapes"][0]["net"]==(None if empty else Q(1,8))
    if not empty:
        assert sample["shapes"][0]["net"]!=Q(1,8)


@pytest.mark.parametrize("column",NONE)
def test_empty(column):
    d=example(True)
    d["support"][0][column]=0
    with pytest.raises(ValueError):
        normalized(d)


@pytest.mark.parametrize("side",[0,1])
@pytest.mark.parametrize("x",[0,1,1/8,-1/4,None,math.inf,-math.inf,math.nan])
def test_wrong(side,x):
    d=example()
    d["shapes"][side]["net"]=x
    with pytest.raises(ValueError):
        normalized(d)


@pytest.mark.parametrize("change",["swap","drop","amount","dup","null_as_zero"])
def test_keys(change):
    d=example(change=="null_as_zero")
    x=d["shapes"]
    if change=="swap":
        x[0]["net"],x[1]["net"]=x[1]["net"],x[0]["net"]
    if change=="drop":
        x.pop()
    if change=="amount":
        x[1]["net_mass"]=1
    if change=="dup":
        x.append(x[0])
    if change=="null_as_zero":
        x[1]["net"]=0
    with pytest.raises(ValueError):
        normalized(d)
