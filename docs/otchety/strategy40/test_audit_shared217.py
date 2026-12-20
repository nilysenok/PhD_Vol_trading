import numpy as np
import pytest

from audit_shared217 import bridge


def test_price_effect_measured_only_on_common_units():
    days = np.array(['2018-11-06','2019-08-15'],dtype='datetime64[D]')
    common = dict(buy=1,side=1,lot=1,o=10.,sell=55,x=11.,day=0,j=2,q=100,net=9895)
    a = [common,dict(common,day=1)]
    b = [dict(common,sell=56,x=12.,q=200,net=39780),dict(common,day=1,q=50,net=4947)]
    result = bridge(a,b,days,0)
    assert result['total']==dict(n=2,same_exit=1,same_size=0,timing=9995,quantity=14942)
    assert result['early']['quantity']==19890 and result['late']['quantity']==-4948
    with pytest.raises(ValueError,match='different purchases'):
        bridge(a,b[:1],days,0)
    b[0]['sell'] = 55
    with pytest.raises(ValueError,match='different price'):
        bridge(a,b,days,0)
