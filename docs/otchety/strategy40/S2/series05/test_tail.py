"""Small isolated examples only, no historical records."""
import numpy as np
import pytest
from series04.test_holds import example,Scenario,trade


@pytest.mark.parametrize("key,night",[('A',1),('B',1),('C',2),('D',0)])
@pytest.mark.parametrize("lots,delay,miss",[(1,0,False),(3,1,True),(5,1,False),(2,0,False)])
def test_partial_cash_after_recovery(key,night,lots,delay,miss):
    from .trim249 import FIELDS,fill
    from .verify_trim249 import replay as verify_partial
    from series04.verify import replay
    from series04.longbook import order
    from book import matrices
    p,e=example()
    p.extra_fields=FIELDS
    p.special_fill,p.special_replay=fill,verify_partial
    cfg=Scenario(capital=17*(lots*101),delay=delay)
    p.close[121,0,45]=101.
    p.open[121:123,0,46:48]=101.255
    p.open[124,0,8]=101.625
    if miss and night:
        p.open[120+night,0,46:53]=p.close[120+night,0,46:53]=np.nan
        p.present[120+night,0,46:53]=False
        p.nbars=p.present.sum(2)
    u=order(p,p.close[:,:,45],p.high[:,:,45],e,224,2)
    b=trade(p,{key:u},cfg,[(key,)])[key]
    assert b['q'][0]==lots and b['trim_q'][0]==(lots//2 if night and not miss else 0)
    assert b['trim_miss'][0]==bool(miss and night)
    m=matrices(p,b,cfg)
    sig={key+x:y for x,y in [('signal',e[120:]),('accept',e[120:]),('weight',np.ones_like(e[120:],float)),
                              ('anchor',u.anchor[120:])]}
    def run():
        return replay(p,sig,b,key,cfg,2,np.full(m['net'].shape,cfg.reserve))
    n,x,l,*_=run()
    assert np.array_equal(n,m['net']) and np.allclose(x,m['exp']) and np.array_equal(m['active'],l)
    if lots>1 and not miss and night:
        assert b['trim_sell'][0]==54*night+46+delay and x[night,0]>x[night+1,0]
        b['trim_credit'][0]+=1
        with pytest.raises(AssertionError):
            run()
