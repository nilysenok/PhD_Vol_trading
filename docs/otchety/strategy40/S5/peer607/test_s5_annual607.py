"""Invented vectors only."""
from fractions import Fraction as Q
import pytest
from peer607 import annual as a


def records():
    return {(*k,'Y',y):dict(active=str(y in a.ACTIVE[k[2]]),effect='1e-12' if y in a.ACTIVE[k[2]] else '')
            for k in a.KEYS for y in a.YEARS}


@pytest.mark.parametrize('bad',[dict(active='True'),dict(active='PASS'),dict(effect='1e-20')])
def test_passive(bad):
    index=records()
    index['A','Q','R1','X','Y','2021'].update(bad)
    with pytest.raises(AssertionError):
        a.collect(index)


@pytest.mark.parametrize('grid',['B7','B4'])
@pytest.mark.parametrize('sign',[1,-1,0])
def test_common_polarity(grid,sign):
    values={k:[sign*x for x in v] for k,v in a.collect(records()).items()}
    entries,leaders,counts=a.joint(values,grid)
    size=len(leaders)
    assert size==(128 if grid=='B7' else 16)
    if not sign:
        assert len(set(leaders))==1 and leaders[0]==(min(map(a.name,a.KEYS)),0)
    for k,(n,m,h) in counts.items():
        expected=size if sign<=0 else (4 if grid=='B4' else 8 if k[2]=='R1' else 16)
        assert n==expected and n<=m<=h==size
        assert entries[k][1][0][0]==sign*len(a.ACTIVE[k[2]])


def test_one_sided_flip_and_tie():
    d,path=a.score([2,-1,3,4,0,0,0],'B4')
    assert d==50 and path[0]==(8,Q(64,50)) and path[1]==(6,Q(36,50))
    assert path[2]==(-6,-Q(36,50))
    values=a.collect(records())
    values['A','Q','R1','X']=(0,0,0,0,0,1,0)
    with pytest.raises(AssertionError):
        a.joint(values,'B7')


@pytest.mark.parametrize('sign',[-1,0,1])
def test_exact_numerator(sign):
    diff=Q(sign,2**70)
    assert a.sensitivity(str(1+diff),'1',10,str(float(1000*diff)),str(sign))==diff*1000
    with pytest.raises(AssertionError):
        a.sensitivity(str(1+diff),'1',10,str(float(1000*diff)),str((sign+2)%3-1))


def test_empty():
    assert a.sensitivity('0','0',0,'','') is None
    with pytest.raises(AssertionError):
        a.sensitivity('0','0',0,'0','0')


def test_zero_difference_nonzero_mass():
    assert a.sensitivity('1/2','1/2',2,'0.0','0.0')==0


@pytest.mark.parametrize('bad',['0.0','0/1',' 0','1'])
def test_exact_zeroes(bad):
    with pytest.raises(AssertionError):
        a.sensitivity(bad,'0',0,'','')


def test_adjacent_float_rejected():
    import math
    near=math.nextafter(1.,2.)
    with pytest.raises(AssertionError):
        a.sensitivity('1/10000','0',1,str(near),'1')
