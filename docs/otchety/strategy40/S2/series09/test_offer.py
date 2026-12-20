import pytest
import numpy as np
from .rules405 import rules,GROUPS
from .verify_offer import decision
from .test_prices import mixed,shock,Scenario


@pytest.mark.parametrize('delay',[0,1])
def test405_offer(delay):
    p=shock()
    b=10+delay
    start=b+1+delay
    p.high[120,0,b:start]=105.
    p.high[120,0,start]=100.
    p.high[120,0,start+1]=101.
    p.close[120,0,start]=99.
    p.high[120,0,start+2]=101.
    p.open[120,0,start+2]=101.
    cfg=Scenario(delay=delay)
    def run():
        books=mixed(p,rules(p),cfg,GROUPS)
        for k,r in books.items():
            a=r[0]
            assert a['q']==books['T'][0]['q']
            t,e,h,w,u,d=decision(p,k,120,0,b,cfg,100.,100.)
            assert (t,e,h,w,u)==(a['trigger'],a['offer'],a['offer_due'],a['sell'] if a['passive'] else -1,a['intrabar'])
        return {k:x[0] for k,x in books.items()}
    y=run()
    a=y['A']
    assert a['passive'] and a['intrabar'] and a['sell']==start+1
    assert a['bars']==start+2-b and a['x']==100.
    assert y['B']['offer_due']==start+1+delay
    assert y['U']['x']==100. and y['U']['sell']==start+2
    assert not y['U']['intrabar']
    p.open[120,0,start]=p.close[120,0,start]=np.nan
    p.present[120,0,start]=False
    p.high[120,0,start:]=100.
    p.open[120,0,start+2]=98.
    p.open[120,0,51:53]=p.close[120,0,51:53]=np.nan
    p.present[120,0,51:53]=False
    p.nbars=p.present.sum(2)
    z=run()
    assert z['A']['early_miss'] and not z['A']['passive'] and z['A']['sell']==62
    assert not z['B']['offer_due'] and z['B']['net']==z['F']['net']
