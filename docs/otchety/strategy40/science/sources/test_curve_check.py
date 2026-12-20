from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction as Q
from itertools import product

import pytest
import curve_check as a
import curve_clock as c


def explicit(g):
    (x,y,z),(t,u,v),(m,n,p)=g
    return x*(u*p-v*n)-y*(t*p-v*m)+z*(t*n-u*m)


@pytest.mark.parametrize('grid',[
    ((1,0,0),(0,1,0),(0,0,1)),((1,2,3),(3,2,1),(4,4,4)),((2,0,1),(-1,4,0),(0,2,-1))])
def test_range(grid):
    assert a.determinant(grid,0)==(explicit(grid),)*2
    lo,hi=a.determinant(grid)
    for signs in product([-1,1],repeat=9):
        g=[[grid[i][j]+Q(signs[3*i+j],100) for j in range(3)] for i in range(3)]
        assert lo<=explicit(g)<=hi


def test_no_span():
    assert not a.evidence([(i,0,i,2*i) for i in range(16)])['robust']
    assert a.evidence([(0,0,0,0),(1,1,0,0),(2,1,1,0),(3,1,1,1)])['robust']==1


def test_availability():
    d=date(2017,2,1)
    data={d:(Decimal(1),)*12,d+timedelta(days=1):(Decimal(2),)*12}
    view=c.history(data)
    for lag in (2,3):
        t=d+timedelta(days=lag)
        assert not view(t-timedelta(days=1),lag==3)
        assert view(t,lag==3)==((d,1,1,1),)
        assert len(view(t+timedelta(days=1),lag==3))==2
    with pytest.raises(ValueError):
        view(date(2021,12,31))
    with pytest.raises(ValueError):
        view(d,1)
    with pytest.raises(ValueError):
        c.history({d:(None,)*12})


@pytest.mark.parametrize('answer',[1,False,None])
def test_refuse(answer):
    with pytest.raises(ValueError,match='START'):
        c.load(lambda _:answer)
