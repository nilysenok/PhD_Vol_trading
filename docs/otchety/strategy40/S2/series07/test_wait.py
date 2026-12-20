"""Synthetic auctions and late bars, independent of any historical panel."""
import numpy as np
from series04.test_holds import example,Scenario
from series04.longbook import order
from series06.at_open import mixed
from .orders import install,GROUPS
from .rules298 import calendar


def execute(p,x,cfg):
    src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
    orders=install(p,src,calendar(np.full(x.shape,43)))
    return mixed(p,orders,cfg,GROUPS)


def test_late_order_guard_and_quantity_do_not_see_new_bars():
    for delay in (0,1):
        for px in (99.,100.5,100.51,np.nan):
            p,x=example()
            h=51+delay
            p.open[120,0,h]=px
            p.volume[120,0,h]=1.
            p.present[120,0,h]=np.isfinite(px)
            if delay:
                p.close[120,0,51]=10.
            b=execute(p,x,Scenario(delay=delay))
            row,=b['C']
            assert row['buy']==h and row['guard']==100.5 and row['posted']==5848
            assert b['A'][0]['buy']==49+delay and b['B'][0]['buy']==46+delay
            if px<=100.5:
                assert row['q']==row['posted'] and row['sell']==224
            else:
                assert not row['q'] and row['sell']==-1 and not row['future_net'].any()
                assert row['status']==('guard' if np.isfinite(px) else 'no_open')


def test_missing_previous_quote_cannot_post_or_choose_a_new_hour():
    p,x=example()
    p.close[120,0,48]=np.nan
    p.present[120,0,48]=False
    b=execute(p,x,Scenario())
    a,=b['A']
    assert a['status']=='filter' and not a['posted'] and not a['q'] and a['buy']==49
    assert b['T'][0]['q'] and b['D'][0]['q'] and not b['D'][0]['posted']
