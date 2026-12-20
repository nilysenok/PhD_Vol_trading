from itertools import product
from decimal import Decimal as D
from deposit_precision import grid,feasible


def test_grid():
    assert grid(map(D,['10','1.2000','99.0']))==D('0.1')
    assert grid(map(D,['100','10']))==1


def test_exact():
    boxes=[(a,b) for a,b in product(range(5),repeat=2) if a<=b]
    for x,y,z in product(boxes,repeat=3):
        values=lambda v:range(v[0],v[1]+1)
        assert feasible(x,y,z)==any(min(p,r)==q for p,q,r in product(values(x),values(y),values(z)))
