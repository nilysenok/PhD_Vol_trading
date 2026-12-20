import numpy as np
import pytest
from series07.at_open import mixed
from .test_prices import Scenario,shock


@pytest.mark.parametrize('delay',[0,1])
def test394_common_order_before_price(delay):
    from .rules394 import construct,GROUPS,overlap
    from .verify_impulse import shared
    p=shock()
    n=np.zeros(p.close.shape[:2],bool)
    n[120,0]=True
    def run():
        z=np.zeros_like(n,float)
        return mixed(p,construct(p,z,z,n,n),Scenario(delay=delay),GROUPS)
    b=run()
    a=b['A'][0]
    assert a['sell']==b['N'][0]['buy']==46+delay
    assert b['B'][0]['sell']==51+delay and b['C'][0]['sell']==100+delay
    r=overlap(p,b['A'],b['N'])
    assert r[0,2,0]==1 and r[0,3,0]==0
    assert np.array_equal(r,shared(p,b['A'],b['N']))
    p.open[120,0,46+delay]=100.
    p.close[121,0,1]=np.nan
    x=run()
    assert x['N'][0]['status']=='guard'
    assert x['A'][0]['trigger']==a['trigger'] and x['A'][0]['sell']==a['sell']
    assert x['C'][0]['sell']==62 and x['C'][0]['morning']==-1
