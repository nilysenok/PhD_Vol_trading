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
