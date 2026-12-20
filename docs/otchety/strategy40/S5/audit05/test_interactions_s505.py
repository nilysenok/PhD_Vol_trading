"""No execution data. Exercise supported, missing and arithmetic-sensitive interactions."""
from fractions import Fraction as F
import json

import pytest
from audit05.aggregate import conditional


def fixture(last,dates=20):
    n=4
    means=[[str(x)]*3 for x in (0,4,5)]+[[str(x) for x in last]]
    cells=[[F(x) for x in g] for g in means]
    fields={'sides':n,'label':'C_XX','status':'SUPPORTED' if dates>=20 else 'INSUFFICIENT',
            'weight':dates,'common':int(dates>0),'cells':1}
    if not dates:
        fields.update({key:None for key in ('means','contrasts','contrast','agreement','prefix','within',
                                           'sign','fresh','exact')})
    else:
        contrasts=[]
        for f in (lambda x:x-4,lambda x:x-5,lambda x:x,lambda x:x-9):
            v=list(map(f,last))
            signs=[(x>0)-(x<0) for x in v]
            contrasts.append(dict(ratios=[[str(x.numerator),str(x.denominator)] for x in v],
                                  signs=signs,agreement=len(set(signs))==1))
        fields.update(means=json.dumps(means),prefix=json.dumps([str(a-b) for a,b,c in cells]),
                      within=json.dumps([str(b-c) for a,b,c in cells]),
                      contrasts=json.dumps(contrasts),sign=1,fresh=1,exact=1,
                      contrast=float(last[0]-4),agreement=all(q['agreement'] for q in contrasts))
    for j in range(n):
        for tag in ('matched','raw'):
            for f,m in [('n',dates),('dates',dates),('tickers',min(5,dates))]:
                fields[f'{tag}{j}_{f}']=m
    return fields


@pytest.mark.parametrize('level,answer',[(6,-1),(9,0),(10,1)])
def test_individual_gains_not_enough(level,answer):
    q=fixture([F(level)]*3)
    conditional(q)
    effects=json.loads(q['contrasts'])
    assert [r['signs'][0] for r in effects]==[1,1,1,answer]
    assert q['agreement']


@pytest.mark.parametrize('size',[0,19,20])
def test_distinguish_omission_zero_and_insufficient(size):
    q=fixture([F(9)]*3,dates=size)
    conditional(q)
    assert (q['contrasts'] is None)==(size==0)
    assert (q['status']=='SUPPORTED')==(size>=20)
    if size:
        assert json.loads(q['contrasts'])[-1]['signs']==[0,0,0]


def test_interaction_disagreement_alone():
    d=F(1,2**49)
    q=fixture([9+d,F(9),9-d])
    conditional(q)
    assert not q['agreement'] and (q['sign'],q['fresh'],q['exact'])==(1,1,1)
    assert json.loads(q['contrasts'])[-1]['signs']==[1,0,-1]
    q['agreement']=True
    with pytest.raises(AssertionError):
        conditional(q)
