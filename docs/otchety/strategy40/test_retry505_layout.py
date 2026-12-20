"""Artificial examples of an absent conditional mean and the response to missing columns."""
from itertools import product

import pytest

from audit_retry505 import validate


def sample():
    rows=[]
    for name,p in product(['C_XX','C_YY','E_C_XX','E_C_YY'],['R1','R2']):
        row=dict(book=name,part=p,sides=4,weight=0,common=0,status='INSUFFICIENT',
                 means=None,sign=None,contrasts=None,contrast=None,fresh=None,exact=None)
        for i,k in product(range(4),['n','dates','tickers']):
            row[f'matched{i}_{k}']=0
        rows.append(row)
    current=list(rows[0])
    extra=[f+str(i) for i in [2,3] for f in ['initial','old','new','first_range','repeat_range','lag','bars']]
    return current+extra,current,rows


def test_empty_four_way():
    validate('support',*sample())


@pytest.mark.parametrize('bad',[{'weight':1},{'common':1},{'matched2_n':2},{'fresh':0},
                                 {'means':[0,0,0,0]},{'sign':0},{'book':'E_C_XX'}])
def test_mixed_or_invalid(bad):
    expected,current,rows=sample()
    rows[0].update(bad)
    with pytest.raises(ValueError):
        validate('support',expected,current,rows)


def test_wrong_shape():
    expected,current,rows=sample()
    for key,fields in [('support',current[:-1]),('support',expected[:-1]),('exclusions',current)]:
        with pytest.raises(ValueError):
            validate(key,expected,fields,rows)
