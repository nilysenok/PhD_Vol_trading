import numpy as np
import pytest

from audit_crowd368 import literal, sectors, snapshot, effect


def test_strictly_prior_trades_only():
    start=np.array([80000,80000,80014])
    end=np.array([80010,80012,80022])
    slots=np.array([79999,80000,80001,80010,80011,80012,80013,80014,80015])
    assert snapshot(start,end,np.array([0,16,16]),slots).tolist()==[
        0,0,65537,65537,65536,65536,0,0,65536]


def test_simultaneous_exit_and_later_purchase():
    got=snapshot(np.array([2,5]),np.array([5,12]),np.array([0,1]),np.array([5,6]))
    assert got.tolist()==[1,2]


def test_no_two_positions_on_same_instrument():
    with pytest.raises(ValueError,match='overlap'):
        snapshot(np.array([5,10]),np.array([10,14]),np.array([3,3]),np.array([1]))


def test_own_bit_excluded():
    groups=literal("SECTORS=('A C','B D E','F G','H I')",'SECTORS')
    names=list('ABCDEFGHIJKLMNOPQ')
    assert sectors(names,groups).tolist()==[4,24,1,18,10,64,32,256,128]+[0]*8
    with pytest.raises(ValueError,match='overlap'):
        sectors(names,groups[:3]+('E J',))


def test_effect_on_simultaneous_and_later_sizes():
    b=np.zeros(2,dtype=[(k,'i8') for k in 'day j buy sell o x q net cohort effective'.split()])
    b['q']=[3,4]
    b['cohort']=[2,1]
    c=b.copy()
    c['q']=[5,3]
    b['net']=[-300,420]
    delta=effect('A',b,c)
    assert delta['rule']['cents']==-300 and delta['other']['cents']==420
    b['sell'][0]=1
    with pytest.raises(ValueError,match='common prices'):
        effect('A',b,c)
