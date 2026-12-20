import json
from fractions import Fraction

import pytest

from audit_s506_release import contrast, release, verify


PINS=[
    "189c022e295594f6cf84831637e511945c502eeb93f445a59a58000209d4e084",
    "f7a092d6dafbe8e775671dc15c3ad5fca67b2aca66106b6e379fb0d0186e6ea7",
    "51a170d2fbc97a41aa8d41fdeea9d71a9c0f1f179673515d59c25d710848d78f"
]


def test_complete(capsys):
    assert verify(PINS)==(6922240,7393280)
    out=capsys.readouterr().out
    for part in ('cash 38 14751','positive 38 15638','matrix 38 20257'):
        assert part in out


def test_binding():
    with pytest.raises(ValueError,match='synthetic only'):
        release('R',PINS[0],0,0)
    with pytest.raises(ValueError,match='positive_01'):
        release('positive',PINS[0],0,0)


def example():
    return dict(weight=1,means='[["1/8","1/8","1/8"],["1/4","1/8","1/8"]]',
                prefix='[0,"1/8"]',within='[0,0]',contrast=0.125,
                sign=1,fresh=0,exact=0,agreement=False)


def test_sign_change():
    row=example()
    assert contrast(row)=='+00'
    row['agreement']=True
    with pytest.raises(ValueError,match='signs'):
        contrast(row)


def test_missing_estimate():
    row=example()
    row['weight']=0
    with pytest.raises(ValueError,match='missing estimates'):
        contrast(row)
    for k in row:
        row[k]=None
    assert contrast(row)=='absent'


def test_opposite_sign_below_float_precision():
    row=example()
    almost=Fraction(1,8)-Fraction(1,2**80)
    assert float(almost)==0.125
    row.update(means=json.dumps([['1/8']*3,['1/4',str(almost),'1/8']]),
               prefix=json.dumps([0,str(Fraction(1,4)-almost)]),
               within=json.dumps([0,str(almost-Fraction(1,8))]))
    with pytest.raises(ValueError,match='signs'):
        contrast(row)
    row['fresh']=-1
    assert contrast(row)=='+-0'
    row['within']='[0,0]'
    with pytest.raises(ValueError,match='starting balance'):
        contrast(row)
