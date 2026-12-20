"""Turnover guards and precommitted lots."""
import numpy as np
from series04.test_holds import example,Scenario
from .test_exits import trial


def test_only_last_five_completed_shock_dates_and_past_bars_limit_amount():
    from .rules287 import ceiling
    p,e=example()
    trial(p,e)
    p.historical=np.zeros_like(e,int)
    p.historical[114:121,0]=10
    p.volume[114:121,0,10]=[1,2,3,4,5,6,1]
    assert ceiling(p,'B',120,0,Scenario(),1000)==300
    p.present[119,0,53]=False
    assert ceiling(p,'B',120,0,Scenario(),1000)==200
    p.volume[120,0,43]=0.
    assert ceiling(p,'C',120,0,Scenario(),1000)==1000
    p.volume[120,0,37:40]=1.
    assert ceiling(p,'C',120,0,Scenario(),1000)==0


def test_posted_is_unchanged_under_better_unavailable_or_expensive_open():
    from .rules288 import submit
    from decimal import Decimal
    p,e=example()
    trial(p,e)
    cfg=Scenario(delay=1)
    for k in 'ABC':
        for opening in [101.,99.,np.nan,100.]:
            p.open[120,0,44]=opening
            p.present[120,0,44]=np.isfinite(opening)
            p.volume[120,0,44]=opening*100.
            row={}
            order=submit(p,k,120,0,44,Decimal(10000),1,cfg,row)
            assert row['posted']==99 and row['guard']==(100. if k=='B' else 100.5)
            if opening<=100.:
                assert order[-1]==99
            else:
                assert order is None and row['status'] in ('no_open','guard')
