import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug501 import validate,align,aggregate


def test_weight():
    p = pd.DataFrame(dict(rv=[.5,1.,2.,4.],ticker=['A','B','B','B']))
    _,value = aggregate(p,np.ones(4),np.full(4,np.inf))
    assert value==(-.5+np.log(2))/2
    _,value = aggregate(p,np.ones(4),np.full(4,2.))
    assert value==((-0.5+np.log(2))+(1-np.log(2))/3)/2
    with pytest.raises(ValueError):
        aggregate(p,np.ones(4),np.zeros(4))


def test_keys():
    p = pd.DataFrame(dict(ticker=np.arange(17),rv=1.,date=1,tp=2,f=1.))
    validate(p)
    with pytest.raises(ValueError):
        validate(p.iloc[:-1])
    with pytest.raises(ValueError):
        validate(pd.concat([p,p]))
    for q in (p.iloc[1:],p.assign(tp=3),p.assign(rv=2.)):
        with pytest.raises(AssertionError):
            align(p,q,'f')
    with pytest.raises(ValueError):
        align(p,p.assign(f=np.nan),'f')
