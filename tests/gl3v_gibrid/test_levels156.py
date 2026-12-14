import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug156_158 import levels,effects


@pytest.mark.parametrize('n',[156,157,158])
def test_levels_and_causal_fit(n):
    p = pd.DataFrame(dict(date=pd.date_range('2015-01-01',periods=90),ticker='A',
                          L=np.exp(np.arange(90)/100),f_harj=1.,rv=1.5,H152_P22=1.))
    p = p.assign(tp=p.date+pd.Timedelta(days=5)).sample(frac=1,random_state=1)
    z,zk = levels(p)
    p = p.assign(z=z,zK=zk)
    assert p.loc[5,'z']==0
    assert p.loc[89,'z']==pytest.approx(.37)
    assert (zk==0).all()
    q = p.copy()
    t = p.loc[75,'date']
    q.loc[q.tp>=t,'rv'] = 1.e6
    q.loc[q.date>t,'L'] = 1.e6
    q['z'],q['zK'] = levels(q)
    before = p.date<=t
    altered = effects(q,n)
    for k,b in effects(p,n).items():
        np.testing.assert_array_equal(b[before],altered[k][before])
        assert b[p.date.eq(t)].item()>0
