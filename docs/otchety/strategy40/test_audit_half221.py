"""Artificial positions for the independent audit of fractional fills."""
import numpy as np
import pytest

from audit_half221 import check_positions, episodes


def example():
    weight=np.array([0,1,.5,.5,1,0,.5,0,.5])[:,None]
    held=weight>0
    return weight,np.diff(weight,axis=0,prepend=0.),np.diff(held.astype(int),axis=0,prepend=0),held


def test_half_steps():
    flow,c0,c,full,half=check_positions(*example())
    assert c.item()==9 and c0.item()==10
    assert {k:v.item() for k,v in flow.items()}==dict(add=1,cut=1,buy_half=2,sell_half=1)
    assert full.item() and half.item()


@pytest.mark.parametrize('which',[0,1,2,3])
def test_bad_event(which):
    tape=example()
    tape[which][2,0]=[.25,0,-1,False][which]
    with pytest.raises(ValueError):
        check_positions(*tape)


def test_open_edge():
    w,_,f,_=example()
    data=np.array([[0,1,5,0,0],[0,6,7,0,0],[0,8,9,0,1]])
    episodes(w,f,data)
    data[-1,-1]=0
    with pytest.raises(ValueError,match='trade dates'):
        episodes(w,f,data)
