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


def test_late_better_candidate_cannot_replace_the_first_hour_order():
    from .rules289 import choose
    t={1:10,2:10,3:13,4:16}
    z={1:-5.,2:-6.,3:-50.,4:-3.}
    v={1:5.,2:1.,3:500.,4:np.nan}
    a,b,c=choose(t,z,{j:1. for j in t},v)
    assert a=={2,4} and b=={1,4} and 1 in c
    v[2]=v[1]
    z[2]=z[1]
    assert choose(t,z,{j:1. for j in t},v)[:2]==({1,4},{1,4})
