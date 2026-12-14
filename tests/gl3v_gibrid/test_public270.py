import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug270_272 import jump


def test_public():
    day = pd.Timestamp('2025-03-05')
    keys = pd.DataFrame(dict(ticker=['A','B'],date=day))
    e = keys.iloc[::-1].assign(record=pd.to_datetime(['2025-03-07','2025-03-10']),cash=[1.,2.])
    price = keys.assign(close=10.,price_date=day-pd.Timedelta('1d'))
    pf = pd.to_datetime(['2025-03-10','2025-03-08'])
    np.testing.assert_allclose(jump(keys,e,price,pf,False),[.04,0.])
    with pytest.raises(ValueError):
        jump(keys,e,price.assign(price_date=day),pf,False)
