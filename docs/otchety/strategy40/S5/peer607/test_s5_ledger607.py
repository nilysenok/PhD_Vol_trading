"""Small algebra tests for the announced table dictionary, no input files."""
from collections import Counter
from fractions import Fraction as Q
import pytest
from peer607 import ledger as m


def test_checks():
    s=m.conditions()
    assert Counter(s.values())=={'A':78,'B':62,'C':62}
    assert (len(m.ALL),len(m.support()),len(s))==(51,242,202)
    assert len(list(m.product_lines(m.REQUIRED,m.AXES)))==100
    assert s['D_net:E_A~E_AS:R2']==s['D_move:E_A~E_AS:R2']=='A'
    assert s['B:R1:day_X']=='B' and s['E_C:R2:vs_REF']=='C'
    assert ('C','TIME','R2','prompt') in m.support()
    assert ('E_A','REF','R2','added') in m.support()
    assert ('E_C','E_CH','R1','D_right') in m.support()
    assert ('REF','R1','DAY') not in m.timing() and ('Q','R1','NIGHT') not in m.timing()
    assert ('E_Q','R2','NIGHT') in m.timing()


@pytest.mark.parametrize('bad',['','1.2','NaN','-Infinity','1_000',' 1','2 ',None,True])
def test_bad_count(bad):
    assert m.integer('12.0')==12
    with pytest.raises(AssertionError):
        m.integer(bad)


@pytest.mark.parametrize('bad',['','PASS','TRUE',1,None])
def test_bit(bad):
    assert m.bit('True') and not m.bit('False')
    with pytest.raises(AssertionError):
        m.bit(bad)


@pytest.mark.parametrize('c,d,b',[(99,104,1),(100,104,1),(100,105,2),(101,104,3),(101,105,4)])
def test_band(c,d,b):
    assert m.band(102,98,c,d)==b


def cells():
    return {('p',1,'left'):2,('p',1,'right'):1,('q',2,'left'):3,('q',2,'right'):2,('z',3,'left'):4}


@pytest.mark.parametrize('k,l,h',[(0,0,0),(1,Q(1,2),Q(2,3)),(2,1,Q(4,3)),(4,Q(7,3),Q(5,2)),(5,3,3)])
def test_linear_program(k,l,h):
    sizes=cells()
    w=m.masses(sizes)
    assert w=={('p',1):1,('q',2):2,('z',3):0}
    assert m.limits(sizes,w,'left',k)==(l,h)
    assert m.limits(sizes,w,'right',2)==(2,2)


@pytest.mark.parametrize('n',[-1,6,1.0,True])
def test_bad_tag(n):
    rows=cells()
    with pytest.raises(AssertionError):
        m.limits(rows,m.masses(rows),'left',n)


def test_controlled_zero():
    assert m.contrast(Q(),Q(),0) is None
    assert m.contrast(Q(),Q(),1)==0
    f=Q(1,2**70)
    assert m.contrast(Q(1)+f,Q(1),5)==f*2000
    with pytest.raises(AssertionError):
        m.contrast(Q(1),Q(1),0)


@pytest.mark.parametrize('bad',['wrong_index','missing','mass','num'])
def test_ticker(bad):
    tickers=['p','q','z',*map(str,range(14))]
    weights=m.masses(cells())
    base=(3,Q(2),-Q(1))
    records=dict.fromkeys(tickers,base)
    records.update(p=(2,Q(5),-Q(2)),q=(1,-Q(3),Q(1)))
    m.excluded(tickers,weights,base,records)
    if bad=='missing':
        records.pop('p')
    elif bad=='wrong_index':
        records['p'],records['q']=records['q'],records['p']
    elif bad=='mass':
        records['p']=(2,Q(5),-Q(3))
    else:
        records['p']=(2,Q(6),-Q(2))
    with pytest.raises(AssertionError):
        m.excluded(tickers,weights,base,records)
