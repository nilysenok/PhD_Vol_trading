import numpy as np
import pytest
from series07.at_open import mixed
from .test_prices import Scenario,shock


@pytest.mark.parametrize('delay',[0,1])
def test388_sequence(delay):
    from .rules388 import rules,GROUPS
    p=shock()
    p.close[120,0,1:7]=[99.5,100.,100.,100.,100.,100.5]
    p.close[120,0,10:16]=[99.5,99.5,np.nan,100.,100.5,100.51]
    p.present[120,0,12]=False
    p.open[120,0,12]=np.nan
    p.nbars=p.present.sum(2)
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['trigger']==10+delay and b['A']['hit']==13
    assert b['B']['trigger']==15 and b['C']['trigger']==(14 if delay else 11)
    assert b['F']['trigger']==-1 and b['T']['trigger']==13
    p.close[120,0,13:51]=98.
    a=run()
    assert b['A']['sell']==a['A']['sell'] and a['A']['hit']==-1
    p.close[120,0,50]=101.
    p.present[120,0,51:53]=False
    p.close[120,0,51:53]=p.open[120,0,51:53]=np.nan
    p.nbars=p.present.sum(2)
    x=run()['B']
    assert x['early_due']==51+delay and x['early_miss'] and x['sell']==62


def test388_daily_market_has_no_stock_dimension():
    from .rules388 import rules,GROUPS
    from .milestone import same
    p=shock()
    b=mixed(p,rules(p),Scenario(),GROUPS)
    p.market[121,8,0]=110.
    t=same(p,b['A'],b['F'])
    assert t['paired']==[1,0] and t['equal'][0]<t['profit'][0]


@pytest.mark.parametrize('delay',[0,1])
def test389_one_cent_actual_exit(delay):
    from .rules389 import rules,GROUPS,pays
    assert pays(10.,1,999,0) and not pays(10.,1,1000,0)
    p=shock()
    p.close[120,0,10:14]=[99.,98.5,np.nan,98.5]
    p.open[120,0,12]=np.nan
    p.present[120,0,12]=False
    p.nbars=p.present.sum(2)
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['trigger']==(-1 if delay else 10)
    assert b['B']['trigger']==10+delay and b['B']['net']<0
    assert b['C']['trigger']==(13 if delay else 11)
    p.close[120,0,10:50]=98.
    p.close[120,0,12]=np.nan
    p.close[120,0,50]=99.
    a=run()
    assert a['C']['trigger']==50 and a['C']['sell']==51+delay
    p.close[120,0,50]=np.nan
    assert run()['C']['sell']==62


@pytest.mark.parametrize('delay',[0,1])
def test390_consecutive(delay):
    from .rules390 import rules,GROUPS
    p=shock()
    p.high[120,0,10:]=97.
    p.high[120,0,10:12]=98.
    p.close[120,0,12:]=96.
    p.high[120,0,12]=np.nan
    p.close[120,0,12]=p.open[120,0,12]=np.nan
    p.present[120,0,12]=False
    p.nbars=p.present.sum(2)
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['trigger']==14 and b['B']['trigger']==18
    assert b['F']['sell']==16+delay and b['T']['sell']==51+delay
    p.close[120,0,20]=p.high[120,0,20]=100.
    x=run()
    assert x['A']['sell']==b['A']['sell'] and x['B']['sell']==b['B']['sell']
    assert x['C']['trigger']==21 and x['C']['sell']==22+delay


@pytest.mark.parametrize('delay',[0,1])
def test391_majority_and_index(delay):
    from .rules391 import rules,GROUPS
    p=shock()
    p.market[120,10:51,3]=99.
    p.market[120,50,3]=98.
    p.close[120,13:,10:51]=np.nan
    p.close[120,1:7,10:51]=98.
    p.close[120,7,30]=98.
    p.close[120,12,30]=np.nan
    p.close[120,7,31]=98.
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['trigger']==10+delay and b['C']['trigger']==50
    assert b['C']['sell']==51+delay and b['B']['trigger']==31
    p.market[120,3,3]=np.nan
    b=run()
    assert b['A']['trigger']==b['C']['trigger']==-1
    assert b['B']['trigger']==31


@pytest.mark.parametrize('delay',[0,1])
def test392_evening_signal(delay):
    from .rules392 import rules,GROUPS
    from series04.test_holds import example
    p,_=example()
    p.split=10
    p.close[120,0,42:44]=98.
    p.open[120,0,43:45]=98.
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['buy']==43+delay and b['A']['sell']==44+delay
    assert b['B']['sell']==45+delay and b['C']['sell']==62 and b['C']['trigger']==50
    p.close[120,0,44]=np.nan
    p.close[120,0,50]=98.
    x=run()
    assert x['A']['sell']==b['A']['sell']
    assert x['B']['sell']==x['C']['sell']==51+delay
    assert x['C']['hit']>=0 and x['C']['trigger']==-1 and not x['C']['future_net'].any()


@pytest.mark.parametrize('delay',[0,1])
def test393_morning_after_missing_evening(delay):
    from .rules393 import rules,GROUPS
    p=shock()
    p.close[120,0,1]=99.5
    p.close[120,0,50]=99.5
    def run():
        return {k:x[0] for k,x in mixed(p,rules(p),Scenario(delay=delay),GROUPS).items()}
    b=run()
    assert b['A']['sell']==56+delay and b['B']['sell']==62
    assert b['C']['morning']==0 and b['C']['sell']==56+delay
    p.close[121,0,1]=np.nan
    assert run()['C']['morning']==-1
    p.close[121,0,1]=99.
    p.present[121,0,7]=False
    p.open[121,0,7]=p.close[121,0,7]=np.nan
    p.close[120,0,50:53]=np.nan
    p.present[120,0,51:53]=False
    p.open[120,0,51:53]=np.nan
    p.nbars=p.present.sum(2)
    x=run()
    assert x['C']['morning']==1 and x['C']['due']==61+delay and x['C']['sell']==62
    assert x['A']['early_miss'] and x['A']['due']==62
