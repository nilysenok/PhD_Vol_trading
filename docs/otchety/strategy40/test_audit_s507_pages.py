"""Synthetic edge cases for unit conversion and sign-flip grids."""
import pytest
import audit_s507_pages as a


@pytest.mark.parametrize('nom,amt,bp', [('0,9995','0,0059','10'),('1,000','−0,0059','−10')])
def test_interval(nom,amt,bp):
    a.unit(1,nom,amt,bp)


@pytest.mark.parametrize('n,nom,amt,bp', [(1,'0,9995','0,0059','0,001'),
    (0,'0','0','0'),(1,'0,9995','0,0059','−10'),(2,'1','0','0')])
def test_invalid(n,nom,amt,bp):
    with pytest.raises(ValueError):
        a.unit(n,nom,amt,bp)


def test_empty():
    a.unit(0,'0','0','—')


@pytest.mark.parametrize('bits',[4,7])
def test_sign_symmetry(bits):
    grid=a.grid([[1,0,-1]]*7,[1]*7,bits)
    assert grid[0]==[1,0,-1] and grid[-1]==[-1,0,1]
    assert sum(x[0]>=1 for x in grid)==1 and sum(x[1]>=0 for x in grid)==2**bits
    assert grid[1][0]==(0 if bits==4 else a.F(1,2))
