"""Small arithmetic examples. No file or book reads."""
from decimal import Decimal as D
from fractions import Fraction
import pytest
from audit06.evidence import masks,route,mean,difference
from audit06.narrative import run


@pytest.mark.parametrize('size',[16,128])
@pytest.mark.parametrize('x',[0,1,-1,37])
def test_one_sign(size,x):
    got=masks({k:[x]*7 for k in 'ABC'},[1]*7,size)
    hits=1 if x>0 else size
    assert all(row==[x,hits,hits,min(size,3*hits)] for row in got.values())


@pytest.mark.parametrize('size',[16,128])
def test_opposite_and_zero(size):
    got=masks(dict(A=[1]*7,B=[-1]*7,C=[0]*7),[1]*7,size)
    assert got['A']==[1,1,2,3]
    assert got['B']==[-1,size,size,size]
    assert got['C']==[0,size,size,size]


def test_fewer_dates():
    rows=masks(dict(A=[1]*7,B=[2]*7,C=[3]*7),[2,2,2,1,1,1,1],128)
    assert rows['A'][0]==Fraction(4,7)
    assert rows['B'][0]==Fraction(8,7)
    assert rows['C'][0]==Fraction(12,7)


@pytest.mark.parametrize('missing',['A','B','C'])
def test_exact_family(missing):
    with pytest.raises(AssertionError):
        masks({k:[1]*7 for k in 'ABC' if k!=missing},[1]*7,128)


@pytest.mark.parametrize('value',[None,D(0),D('.02')])
def test_missing_or_zero(value):
    rows=[dict(v_n=int(value is not None),v_sum=value)]
    assert mean(rows,'v')==value
    got=difference({'v':value},{'v':D(0)},'v',10000)
    assert (got=='—')==(value is None)


@pytest.mark.parametrize('sold',[0,1,2])
def test_censored(sold):
    fees=D(5)*(2+sold)/2
    r=dict(n=2,holding_n=sold,holding_sum=D(0) if sold else None,
           closing_n=2,closing_sum=D(0),gap_n=2,gap_sum=D('.01'),before_n=2,
           before_sum=D('.03'),queue_n=2,queue_sum=D('.002'),net_n=2,net_sum=D(0))
    assert route([r])==[2,'0','50,000','100,000','150,000','10,000',sold,
                        '0' if sold else '—',f'{fees:.3f}'.replace('.',','),
                        f'{fees:.3f}'.replace('.',','),'0']
    assert len(route([]))==len(route([r]))


@pytest.mark.parametrize('number,sha',[('01','0'*64),('02','')])
def test_bad_entry(number,sha):
    with pytest.raises(ValueError):
        run(number,sha)
