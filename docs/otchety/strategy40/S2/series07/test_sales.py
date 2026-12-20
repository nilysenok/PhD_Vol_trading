"""Check binding exit orders on generated sessions."""
import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .orders import install
from .at_open import mixed


def test_end_of_first_session_all_orders_known_in_advance():
    from .rules311 import execute,GROUPS,detail
    for delay in (0,1):
        p,x=example()
        p.split=2
        src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
        p.execute=execute
        p.present[121,0,46:52]=False
        p.open[121,0,46:52]=np.nan
        p.open[121,0,52]=101.
        rows=install(p,src,dict.fromkeys('ABCDU',46))
        cfg=Scenario(delay=delay)
        b=mixed(p,rows,cfg,GROUPS)
        assert [b[k][0]['sell'] for k in 'ABCU']==[56+delay,62,106,224]
        assert b['C'][0]['due']==100+delay
        assert detail(p,b,{},cfg)['C']['step']['profit'][0]>0
        b['C'][0]['q']-=1
        with pytest.raises(AssertionError):
            detail(p,b,{},cfg)


def test_return_to_target_uses_close_and_does_not_guarantee_price():
    from .rules312 import execute,GROUPS,detail
    for delay in (0,1):
        p,x=example()
        p.split=2
        p.h=np.full(x.shape,37)
        src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
        p.execute=execute
        p.close[121,0,1]=99.
        p.close[121,0,2]=120.
        p.close[122,0,1]=101.
        p.open[122,0,2:4]=np.nan
        p.present[122,0,2:4]=False
        p.open[122,0,4]=90.
        rows=install(p,src,dict.fromkeys('ABCDUV',46))
        cfg=Scenario(delay=delay)
        b=mixed(p,rows,cfg,GROUPS)
        assert [b[k][0]['due'] for k in 'ABCV']==[100+delay,100+delay,110+delay,56+delay]
        assert b['C'][0]['sell']==112
        z=detail(p,b,{},cfg)['C']
        assert z['early_loss']==z['missed']==1
        assert z['by_night'][1]<0 and z['short']['changes']==[1,0]
