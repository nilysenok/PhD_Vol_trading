import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug189_191 import components


@pytest.mark.parametrize('n',[189,190,191])
def test_unresolved(n):
    p = pd.DataFrame([(i,t) for t in pd.date_range('2019-01-01',periods=5) for i in range(17)],
                     columns=['ticker','date'])
    p = p.assign(tp=p.date+pd.Timedelta(days=1),rv=np.where(p.ticker<3,21.,1.),H152_P22=1.)
    q = p.copy()
    q.loc[q.tp>=p.date.max(),'rv']=.1
    for (k,u,r,v),(_,a,b,c) in zip(components(p,n),components(q,n)):
        for x,y in zip((u,r,v),(a,b,c)):
            np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(v[:34],0)
        if n==191:
            assert (v==0).all()
        else:
            assert v[34]==pytest.approx(36/20 if n==189 else (12+k*36/20)/(1+k))
