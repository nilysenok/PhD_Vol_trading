import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug387_389 import phases,explain,estimate


def test_sign():
    d = pd.date_range('2015-03-01',periods=5)
    a = pd.DataFrame({'A':[0,0,1,-1,0]},index=d)
    p = pd.DataFrame(dict(ticker='A',date=list(d)+[d[-1]+pd.Timedelta(days=8)]))
    q = phases(p,2,[a,a*0+1.e-12,-a])
    assert q.gC.tolist()==[8,8,0,1,0,8]
    a.iloc[3:]=100
    np.testing.assert_array_equal(q.gC[:4],phases(p,2,[a,a*0,-a]).gC[:4])


@pytest.mark.parametrize('j',[0.,.5])
def test_known(j):
    d = pd.date_range('2015-04-01',periods=16)
    p = pd.DataFrame(dict(ticker='A',date=d,tp=d+pd.Timedelta(days=2),rv=1.,H152_P22=1.,
                          C=1.,M=1.,w=0.,L=1.,f_harj=1.,D=0.))
    a = pd.DataFrame({'A':np.arange(16)%2},index=d)
    q = phases(p,1,[a,a,-a])
    v = a.A.to_numpy()*j
    mask = p.tp>=d[10]
    alt = q.copy()
    alt.loc[mask,'rv']=12.
    for k,out in estimate(q,v,387).items():
        z = explain(out)
        if not j:
            assert not z[['x2','x3']].to_numpy().any()
        other = estimate(alt,np.where(mask,10.,v),387)[k]
        np.testing.assert_array_equal(z.B[:11],other.B[:11])
        assert not z.B[:3].any()
