from fractions import Fraction as Q
import json
from types import SimpleNamespace
import pytest
import pandas as pd

from s504.settle import Observation,effect
from study04.flow import flat
from report04.cuts import status,verify_effects
from report04.export import lines


def test_status_preserves_denial():
    pos=SimpleNamespace(status='SUPPORTED',sign=1,agreement=True)
    zero=SimpleNamespace(status='SUPPORTED',sign=0,agreement=True)
    sensitive=SimpleNamespace(status='SUPPORTED',sign=1,agreement=False)
    rare=SimpleNamespace(status='INSUFFICIENT',sign=None,agreement=None)
    assert status([rare,zero])=='REJECT'
    assert status([rare,pos])=='INSUFFICIENT'
    assert status([pos,sensitive])=='UNSTABLE'
    assert status([pos,pos])=='POSITIVE'


def test_exact_and_absent():
    a=Observation('2019-01-09','SBER',16,(1,1),True,1.+2**-52,1.,Q(1))
    b=Observation('2019-01-10','SBER',16,(1,1),False,1.,1.,Q(1))
    f=pd.DataFrame([flat(effect([a,b])),flat(effect([]))])
    verify_effects(f)
    f.loc[0,'prefix_yes']='0'
    with pytest.raises(ValueError,match='signed components'):
        verify_effects(f)
    f=pd.DataFrame([flat(effect([]))])
    f.loc[0,'exact_sign']=0
    with pytest.raises(ValueError,match='missingness'):
        verify_effects(f)


@pytest.mark.parametrize('n',[0,499*16+1,23165])
def test_stride(n):
    raw=list(lines(pd.DataFrame(dict(i=range(n)))))
    assert len(raw)<=500
    assert [row[0] for line in raw[1:] for row in json.loads(line)]==list(range(n))
