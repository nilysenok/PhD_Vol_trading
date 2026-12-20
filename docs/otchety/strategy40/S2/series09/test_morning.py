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


def test403_chain_signed():
    from .verify_morning import chain as exact
    from .rules403 import chain
    p=shock()
    b=np.array([(0,0,1,4,10,99.,-100)],dtype=[(k,'i4') for k in ('day','j','q','buy','sell')]+[('o','f8'),('gross','i8')])
    p.open[120,0,1]=99.995
    p.open[120,0,4]=99.
    assert list(chain(p,b)[0])==[1,-.01,-1.,-1.]
    assert np.array_equal(exact(p,b),chain(p,b))


def test404_elapsed():
    import pandas as pd
    from .rules404 import calendar
    p=shock()
    p.calendar=pd.date_range(end='2019-04-05',periods=120)
    def selected(day,last):
        p.calendar=p.calendar[:120].append(pd.date_range(day,periods=18)).append(pd.DatetimeIndex([last]))
        return ''.join(k for k,t in calendar(p).items() if t[120,0])
    assert selected('2019-04-06','2019-05-04')=='ATU'
    assert selected('2019-04-07','2019-05-04')=='TU'
    assert selected('2019-04-08','2019-05-04')=='BTU'
    assert selected('2019-04-09','2019-05-04')=='CTU'
    p.close[119,0,49]=np.nan
    assert selected('2019-04-09','2019-06-05')=='CU'
