"""All rows in this test are fictitious."""
from fractions import Fraction as Q
import pytest
from peer607 import groups as g


def example():
    return [dict(ticker=k,band='1',side=s,n=str(n),weight=str(m),
            **dict.fromkeys(g.FIELDS+g.MONEY,str(x)))
            for k,s,n,m,x in [('T','left',5,1,1),('T','right',1,1,4),
                              ('U','left',4,3,6),('U','right',3,3,8),('V','left',7,0,9)]]


def test_reconstruct_all_stages():
    phases,c,w=g.reconstruct(example(),['T','U','V'])
    assert phases['left','before']['net']==Q(92,16)
    assert phases['left','kept']['net']==Q(29,9)
    assert phases['left','weighted']['net']==Q(19,4)
    assert phases['right','weighted']['net']==7
    g.labeled(c,w,'left','before',16,'16')
    g.labeled(c,w,'left','kept',9,'9')
    g.labeled(c,w,'left','weighted',9,'4')
    g.labeled(c,w,'left','weighted',3,'0.6')
    g.labeled(c,w,'left','weighted',3,'2.25')
    g.labeled(c,w,'left','weighted',0,'0')


@pytest.mark.parametrize('bad',[(0,'0.1'),(9,'3.999999999'),(3,'0.59'),(3,'2.26'),(10,'4')])
def test_bad_tag(bad):
    _,c,w=g.reconstruct(example(),['T','U','V'])
    with pytest.raises(AssertionError):
        g.labeled(c,w,'left','weighted',*bad)


@pytest.mark.parametrize('field,value',[('weight','2'),('n','0'),('band','0'),('side','a'),('net','NaN')])
def test_bad_cell(field,value):
    rows=example()
    rows[0][field]=value
    with pytest.raises(AssertionError):
        g.reconstruct(rows,['T','U','V'])


def test_empty():
    phases,c,w=g.reconstruct([],[])
    assert not c and not w and all(not v['mass'] and v['width'] is None for v in phases.values())
    g.close('',None,'net')
    g.close('3.000000001',3,'net')
    with pytest.raises(AssertionError):
        g.close('3.000000001',3,'width')


def test_mixed_years():
    assert g.year_bound('R2',10,dict(zip(g.ACTIVE['R2'],[5,5,10])))==0
    # All left purchases in first year, all right purchases in second.
    assert g.year_bound('R2',10,dict(zip(g.ACTIVE['R2'],[0,0,10])))==10
    for bad in ([8,9,10],[0,11,0],[0,0,-1]):
        with pytest.raises(AssertionError):
            g.year_bound('R2',10,dict(zip(g.ACTIVE['R2'],bad)))
