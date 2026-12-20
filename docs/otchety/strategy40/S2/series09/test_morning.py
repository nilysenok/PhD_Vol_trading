import numpy as np
import pytest
from series07.at_open import mixed
from .test_prices import shock,Scenario
from .rules403 import calendar,schedule
from .verify_morning import clocks


@pytest.mark.parametrize('delay',[0,1])
def test403_prior_close(delay):
    p=shock()
    p.close[120,0,1:4]=98.
    p.open[120,0,4:6]=98.
    def arms():
        x,y=calendar(p),clocks(p)
        assert all(np.array_equal(x[k],y[k]) for k in x)
        return [v[120,0] for v in x.values()]
    assert arms()==[4,4,0,4]
    p.open[120,0,1]=99.
    p.close[120,0,4:6]=99.5
    p.close[120,0,6]=100.
    assert arms()==[10,4,10,4]
    p.close[120,0,6]=99.99
    assert arms()==[10,4,0,4]
    p.close[120,0,0]=98.
    assert arms()==[10,0,0,4]
    def run():
        z=schedule(p,calendar(p))
        return mixed(p,z,Scenario(delay=delay),[(k,) for k in z])['T'][0]
    a=run()
    assert a['buy']==4+delay and a['sell']==10+delay
    p.open[120,0,4+delay]=100.
    assert run()['status']=='guard'
    p.close[119,0,52]=np.nan
    assert arms()==[0,0,0,0]
