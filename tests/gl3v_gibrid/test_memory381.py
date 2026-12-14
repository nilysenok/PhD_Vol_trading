import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug381_383 import levels,bands,memory


@pytest.mark.parametrize('n,h',[(381,1),(382,5),(383,22)])
def test_memory(n,h):
    days = pd.date_range('2014-06-01',periods=440)
    p = pd.MultiIndex.from_product([days,range(17)],names=['date','ticker']).to_frame(index=False)
    rng = np.random.default_rng(16)
    p['rv'] = rng.uniform(.25,2,len(p))
    p['jump'] = p.rv*rng.random(len(p))
    y = levels(p,n)
    alt = p.copy()
    alt.loc[alt.ticker==0,['rv','jump']] *= 8
    pd.testing.assert_frame_equal(y,levels(alt,n),check_exact=True)
    t = days[-4]
    req = pd.DataFrame(dict(ticker=0,date=[days[0],days[300],t,days[-1]+pd.Timedelta(days=8)]))
    q,x = memory(req,h,bands(y))
    assert pd.isna(q.source_date[0]) and q.source_date[2]==days[-5]
    assert not x[[0,1,3]].any()
    v = y.loc[y.index<t,0].to_numpy()
    a = [np.convolve(v,np.ones(b)/b,'valid')[-252-h:] for b in (1,4,16,64)]
    for j in range(3):
        z = a[j]-a[j+1]
        est = z[-1]*(z[h:]@z[:-h])/(1+z[:-h]@z[:-h])
        assert x[2,j]==pytest.approx(est,abs=1.e-13,rel=1.e-13)
    alt.loc[alt.date>=t,'rv'] *= 10
    np.testing.assert_array_equal(x,memory(req,h,bands(levels(alt,n)))[1])
