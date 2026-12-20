import numpy as np
import pytest

from audit_overlap316 import chronology, span


def trades(day,j,buy):
    return np.array([(day,j,buy,224)],dtype=[('day','i4'),('j','i2'),('buy','i2'),('sell','i2')])


@pytest.mark.parametrize('day',[0,604,608,1500])
def test_s2_316_day_shifts(day):
    y=trades(day+5,1,44)
    assert span(y[0])[1]==(day+9)*54+8
    for gap,key in [(-4,'none'),(-3,'later'),(0,'today'),(1,'prior'),(3,'prior'),(4,'none')]:
        masks=chronology(trades(day+5+gap,1,51),y)
        assert [k for k,m in masks.items() if m[0]]==[key]
    assert chronology(trades(day+5,2,51),y)['none'][0]


def test_s2_316_first_intersection():
    y=np.concatenate([trades(20,1,10),trades(25,1,10)])
    assert chronology(trades(22,1,46),y)['prior'][0]
    with pytest.raises(ValueError):
        chronology(trades(22,1,46),y[::-1])
