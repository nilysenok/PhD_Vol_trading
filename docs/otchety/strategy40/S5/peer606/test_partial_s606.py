from fractions import Fraction
from itertools import combinations
import pytest
from peer606.partial import extremes, group, partition
from peer606.invariants import Compare


@pytest.mark.parametrize('cells',[[],[(2,1)],[(5,1),(4,2),(3,3),(4,0)],[(1,0)],[(3,1),(3,2)]])
def test_exact_limits(cells):
    items=[Fraction(w,s) for s,w in cells if w for _ in range(s)]
    for n in range(len(items)+1):
        possible=[sum(selection) for selection in combinations(items,n)]
        assert extremes(cells,n)==(min(possible),max(possible))
    with pytest.raises(ValueError):
        extremes(cells,len(items)+1)


def example():
    return dict(buys='51',dates='31',papers='7',mass='25.5',net='-3')


def call(row,stage='weighted'):
    return group(row,dict(buys=68,dates=42,papers=17,mass=34 if stage=='weighted' else 68),
                 stage,[(68,34)],Compare(),'example')


def test_fraction():
    assert call(example())==(51,25.5,-3)
    with pytest.raises(ValueError):
        call(example(),'kept')


@pytest.mark.parametrize('field,value',[('buys',51.5),('papers',6.5),('dates',31.1),
                                        ('mass',25.4),('mass',25.6),('mass',-1),('mass','NaN'),
                                        ('mass',''),('net','')])
def test_reject(field,value):
    row=example()
    row[field]=value
    with pytest.raises(ValueError):
        call(row)


def test_together():
    parts=[('up','down','eq')]
    rows={'up':(1,Fraction(1,3),3),'down':(2,Fraction(2,3),0)}
    base=dict(buys=3,mass=1,net=1)
    partition(rows,base,parts,Compare(),'equal')
    for error in [(3,Fraction(2,3),0),(2,.65,0),(2,Fraction(2,3),1)]:
        with pytest.raises(ValueError):
            partition(dict(rows,down=error),base,parts,Compare(),'tamper')


def test_lo_hi_general():
    inp=[(3,1),(3,3)]
    def f(x):
        return group(dict(buys=2,dates=2,papers=1,mass=x,net=0),
                     dict(buys=6,dates=4,papers=2,mass=4),'weighted',inp,Compare(),'test')
    assert f(2/3)[1]==2/3 and f(2)[1]==2
    for x in (2/3-1e-14,2+1e-14):
        with pytest.raises(ValueError):
            f(x)


def test_weighted_rounding():
    from math import nextafter, inf
    from peer606.partial import rounds_to_total
    assert rounds_to_total([],0)
    assert rounds_to_total([1/3,2/3],1)
    assert rounds_to_total([1/3,1/3,1/3],1)
    assert not rounds_to_total([nextafter(1/3,-inf),2/3],1)
    eps=Fraction(3,2**51)
    pair=[float(Fraction(51,2)-eps),float(Fraction(17,2)+eps)]
    assert pair==[25.5,nextafter(8.5,inf)] and rounds_to_total(pair,34)
    assert not rounds_to_total([25.5,nextafter(pair[1],inf),0],34)
    assert rounds_to_total([25.5,8.5,0],34)
    assert not rounds_to_total([nextafter(0,inf),0],0)


def test_unchanged():
    from peer606.matrix03 import unchanged
    unchanged()


def test_single_tag():
    x=dict(buys='0',dates='0',papers='0',mass='0',net='')
    full=dict(buys=2,dates=1,papers=2,mass=1,net=0)
    cells=[(2,1)]
    assert group(x,full,'weighted',cells,Compare(),'x')==(0,0,None)
    assert group(full,full,'weighted',cells,Compare(),'y')==(2,1,0)
    for row in (dict(x,mass=1e-19),dict(full,mass=1-1e-15)):
        with pytest.raises(ValueError):
            group(row,full,'weighted',cells,Compare(),'reject')
