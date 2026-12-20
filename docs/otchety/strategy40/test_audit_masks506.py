from fractions import Fraction
from itertools import product
import pytest
from audit_masks506 import distribution, recount, HERE, COUNT, read, unique, json


def test_multiline_counter():
    raw=read(HERE/'S506_COUNT_01.json',COUNT)
    assert len(raw.splitlines())>1
    data=json.loads(raw,object_pairs_hook=unique)
    assert data['N']==sum(data['current'].values())==20978
    with pytest.raises(ValueError,match='duplicate'):
        json.loads('{"N": 2, "N": 3}',object_pairs_hook=unique)


@pytest.mark.parametrize('size',[16,128])
def test_direct(size):
    dates=[2,2,2,1,3,2,1]
    cols=[[2,1,-1,2,-3,4,0],[1,1,2,1,3,0,-1],[-1,3,1,0,0,-3,2]]
    def evaluate(signs):
        v=signs if size==128 else [signs[i] for i in (0,0,1,1,2,2,3)]
        return [min(Fraction(sum(x*y for x,y in zip(col[:4],v[:4])),7),
                    Fraction(sum(x*y for x,y in zip(col[4:],v[4:])),6)) for col in cols]
    outcomes=[evaluate(s) for s in product([1,-1],repeat=7 if size==128 else 4)]
    for i,r in enumerate(recount(cols,dates,size)):
        target=outcomes[0][i]
        assert r['raw']==sum(y[i]>=target for y in outcomes)
        assert r['maxT']==sum(max(y)>=target for y in outcomes)


def test_ties_include_observed():
    for r in recount([[0]*7]*3,[1]*7,128):
        assert r['raw']==r['holm']==r['maxT']==128


def test_common_policy_required():
    a=distribution([[1],[-1],[0]],1,Fraction(1))
    b=distribution([[-1],[1],[0]],1,Fraction(1))
    assert a==b=={1:1,2:1}
    assert sum(a[x]*b[y] for x in a for y in b if x&y)==2


def test_wrong_grid():
    with pytest.raises(ValueError,match='partition'):
        recount([[1]*7]*3,[1]*7,64)
