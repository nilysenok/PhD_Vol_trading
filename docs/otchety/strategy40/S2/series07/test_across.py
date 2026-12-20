"""A skipped first night does not move the final liquidation."""
import numpy as np
import pandas as pd
from series04.test_holds import Scenario,example
from series04.longbook import order
from book import matrices
from .across import move
from .rules307 import GROUPS,detail
from .at_open import mixed


def test_auction_cutoff_shifted_order_and_delayed_sale():
    for delay in (0,1):
        for close,opening in ((np.nan,90.),(100.,100.5),(100.,100.51)):
            p,x=example()
            p.days=pd.date_range('2018-12-31',periods=19)
            p.split=1
            src=order(p,np.zeros_like(x,float),np.ones_like(x,float),x,224)
            p.close[121,0,0]=close
            p.present[121,0,0]=np.isfinite(close)
            p.open[121,0,1+delay]=opening
            p.open[124,0,8]=np.nan
            p.present[124,0,8]=False
            p.open[124,0,9]=110.
            if delay:
                p.close[121,0,[1,2,8]]=1.
            rows=move(p,src,dict(A=1,B=2,C=8,D=43,T=43,U=46),dict.fromkeys('ABC',1))
            cfg=Scenario(delay=delay)
            b=mixed(p,rows,cfg,GROUPS)
            a,=b['A']
            assert a['trigger_day']==0 and a['day']==1 and a['buy']==1+delay
            if np.isnan(close):
                assert a['status']=='filter' and a['posted']==0
            elif opening>100.5:
                assert a['status']=='guard' and a['posted']==5848
            else:
                assert a['sell']==171 and a['posted']==a['q']==5848
            assert b['T'][0]['sell']==225
            assert b['C'][0]['guard']==100.5 and b['C'][0]['sell']==171
            assert (b['T']['limit']==b['C']['limit']).all()
            m=matrices(p,b['C'],cfg)
            assert not m['active'][0].any() and not m['net'][0].any()
            assert m['active'].sum()==4
            extra=detail(p,b,{},cfg)
            assert extra['C']['years']==extra['C']['halves_crossed']==[1,1,1]
