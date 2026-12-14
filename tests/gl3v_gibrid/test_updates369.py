import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug369_371 import history,signals

def day(i):
    return pd.Timestamp('2016-01-01')+pd.Timedelta(days=i)

def event(key,i,j,status='plan'):
    return dict(isin='A',ref=key,id=100*key+i,known=day(i),time=day(i-1),
                status=status,plan=day(j))

def test_competing():
    e = [event(i,0,20) for i in range(1,6)]
    e += [event(1,1,20),event(2,2,21),event(3,2,20,'cancel'),event(4,2,20)]
    e += [event(6,5,20)]
    p = pd.DataFrame(dict(ticker=['A'],date=[day(5)],PF=[day(6)]))
    a = p.drop(columns='PF').assign(known=day(5),plan=day(20),id='605')
    for future in [[],[event(6,6,20,'cancel')],[event(6,7,23)]]:
        h = history(pd.DataFrame(e+future),370)
        np.testing.assert_allclose(signals(p,a,h),[[.2,.2,.2]],rtol=1e-14)
        assert not signals(p,a,history(pd.DataFrame(e+future),371)).any()
        assert not signals(p,a.assign(plan=day(6)),h).any()

@pytest.mark.parametrize('n',[369,370,371])
def test_censor(n):
    e = pd.DataFrame([event(1,0,6),event(1,1,6),event(1,3,7),event(2,2,7)])
    ids,log = history(e,n)
    assert ('101' in ids)==(n!=370)
    assert ('202' in ids)==(n!=371)
    assert sum((v<=day(2)).sum() for v in log.get(2,[]))==0
