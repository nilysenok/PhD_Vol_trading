"""Missing sales, current decision time, and allocation of a cross-boundary return."""
import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order
from .horizon import setup,trade,GROUPS
from .verify_horizon import earliest_net


def synthetic(choose,delay):
    p,m=example()
    y=p.close[:,:,45]
    n=np.zeros_like(m)
    m[125,0]=m[130,0]=True
    r=order(p,y,y,m,224)
    def run():
        rules=setup(p,r,np.full(m.shape,43),n,choose)
        return trade(p,rules,Scenario(delay=delay),GROUPS)
    return p,n,run


@pytest.mark.parametrize('delay',[0,1])
def test_known_n_and_absence_through_third_evening_only(delay):
    from .rules338 import choose
    p,n,run=synthetic(choose,delay)
    b=run()
    assert len(b['X'])==3 and len(b['A'])==2
    assert b['X'][0]['release']==4 and b['A'][0]['release']==8
    assert b['A'][0]['sell']==440
    n[124,0]=True
    assert run()['A'][0]['nday']==-1
    n[124,0]=False
    n[123,0]=True
    p.close[124,0,1]=99.
    p.present[124,0,8]=False
    a=run()
    assert a['A'][0]['sell']==225 and a['B'][0]['sell']==440 and a['C'][0]['sell']==225
    n[123,0]=False
    n[120,0]=True
    p.close[121,0,1]=np.nan
    p.present[121,0,1]=False
    c=run()
    assert c['B'][0]['sell']==225 and c['C'][0]['sell']==62
    for k in 'ABCTU':
        for field in ('q','guard','limit','debit','posted','buy','release'):
            assert a[k][0][field]==b[k][0][field]==c[k][0][field]
    assert not c['C'][0]['future_net'][1:].any()
    row=b['A'][0]
    assert earliest_net(b['A'],4)==row['net']-sum(row['future_net'][3:])
    p.open[120,0,43+delay]=105.
    a=run()['A'][0]
    assert a['status']=='guard' and a['nday']==-1 and a['release']==8 and not a['future_net'].any()


@pytest.mark.parametrize('delay',[0,1])
def test_missed_sale_quotes_do_not_change_requested_hours(delay):
    from .rules339 import choose
    p,n,run=synthetic(choose,delay)
    for t,h in [(4,46),(5,2),(5,46)]:
        p.present[120+t,0,h+delay]=False
    b=run()
    for k,due in zip('ABC',[262,272,316]):
        assert b[k][0]['due']==due+delay and b[k][0]['sell']==due+delay+1
    n[123,0]=True
    a=run()
    for k in 'ABC':
        assert a[k][0]['sell']==224 and b[k][0]['q']==a[k][0]['q']
        assert a[k][0]['release']==8 and not a[k][0]['future_net'][4:].any()


@pytest.mark.parametrize('delay',[0,1])
def test_additional_evening_only_after_initial_admission(delay):
    from .rules340 import choose
    p,n,run=synthetic(choose,delay)
    b=run()
    n[124,0]=True
    a=run()
    assert a['C'][0]['sell']==278 and a['B'][0]['sell']==a['U'][0]['sell']==440
    assert a['A'][0]['q']==b['A'][0]['q'] and a['A'][0]['nday']==-1
    p.close[125,0,1]=np.nan
    w=run()
    assert w['C'][0]['sell']==w['B'][0]['sell']==440 and w['A'][0]['sell']==278
    p.close[125,0,1]=99.
    assert run()['B'][0]['sell']==278
    n[124,0]=False
    n[127,0]=True
    c=run()
    assert all(c[k][0]['sell']==440 for k in 'ABCU')
    n[121,0]=True
    d=run()
    assert all(d[k][0]['sell']==224 for k in 'ABCU')


@pytest.mark.parametrize('delay',[0,1])
def test_reference_does_not_move_with_fill_or_sale_quote(delay):
    from .rules341 import choose
    p,n,run=synthetic(choose,delay)
    p.open[120,0,40]=101.
    p.open[120,0,41]=99.
    p.close[124,0,:2]=[99.,100.]
    b=run()
    assert [b[k][0]['sell'] for k in 'ABC']==[440,224,440]
    p.open[124,0,8]=120.
    assert run()['A'][0]['sell']==440
    p.close[124,0,1]=101.
    c=run()
    assert [c[k][0]['sell'] for k in 'ABC']==[224,440,224]
    assert c['A'][0]['q']==b['A'][0]['q']
    p.close[124,0,1]=np.nan
    w=run()
    assert all(w[k][0]['sell']==224 for k in 'ABC')


@pytest.mark.parametrize('delay',[0,1])
def test_first_four_gaps_are_frozen_by_sale_time(delay):
    from .rules342 import choose
    p,n,run=synthetic(choose,delay)
    b=run()
    assert [b[k][0]['sell'] for k in 'ABC']==[224,440,224]
    p.close[120:124,0,-1]=100.
    assert all(run()[k][0]['sell']==224 for k in 'ABC')
    p.open[121:125,0,1]=[99.,97.,98.,99.]
    c=run()
    assert [c[k][0]['sell'] for k in 'ABC']==[440,224,440]
    p.close[124,0,-1]=110.
    p.open[125,0,1]=90.
    assert run()['C'][0]['sell']==440
    p.open[124,0,1]=np.nan
    p.present[124,0,1]=False
    d=run()
    assert all(d[k][0]['sell']==224 for k in 'ABC')


@pytest.mark.parametrize('delay',[0,1])
def test_regular_leader_is_known_before_session_and_before_later_change_of_rank(delay):
    from .rules343 import add,choose,GROUPS
    p,m=example()
    y=p.close[:,:,45]
    p.close[119,0,45]=110.
    r=order(p,y,y,m,224)
    def run():
        rules=setup(p,r,np.full(m.shape,43),np.zeros_like(m),choose)
        return trade(p,add(p,rules),Scenario(delay=delay),GROUPS)
    b=run()
    assert b['W'][0]['buy']==25+delay and b['W'][0]['sell']==440
    assert b['A'][0]['sell']==224 and b['B'][0]['sell']==440
    p.close[124,0,45]=120.
    a=run()
    assert a['B'][0]['sell']==278 and a['A'][0]['sell']==224
    p.close[123,0,45]=115.
    c=run()
    assert c['A'][0]['sell']==440 and c['B'][0]['sell']==224
    p.close[120,0,45]=130.
    assert run()['W'][0]['q']==b['W'][0]['q']


def test_available_cash_before_the_shock_and_previous_three_days_only():
    from .rules344 import choose,amounts,OTHERS
    p,_=example()
    j=next(iter(OTHERS))
    def sale(k):
        return choose(p,k,120,j,-1,100.,100,0,Scenario())
    p.volume[120,j]=1.e9
    p.volume[121:124,j,:]=np.array([.95,1.05,1.10])[:,None]*100000.
    amounts(p)
    assert [sale(k) for k in 'ABC']==[224,440,440]
    p.volume[124:,j]=1.e10
    p.volume[121:124,OTHERS[j]]=2.e5
    amounts(p)
    assert [sale(k) for k in 'ABC']==[224,224,440]
    p.volume[121:124,j]=2.e4
    amounts(p)
    assert sale('A')==440
    p.present[122,j,1:14]=False
    amounts(p)
    assert sale('A')==224


@pytest.mark.parametrize('delay',[0,1])
def test_gap_to_industry_needs_all_other_names_and_no_sale_quote(delay):
    from .rules345 import choose,OTHERS
    p,_=example()
    j=next(j for j in OTHERS if len(OTHERS[j])==2)
    p.entries=dict.fromkeys('ABC',np.full(p.close.shape[:2],43))
    p.close[124,j,1]=99.
    def run():
        return [choose(p,k,120,j,-1,100.,100,0,Scenario(delay=delay)) for k in 'ABC']
    assert run()==[440,440,278]
    h=OTHERS[j][0]
    p.close[125,h,1]=np.nan
    assert run()==[440,440,332]
    p.open[120,h,43+delay]=np.nan
    assert run()==[224]*3


@pytest.mark.parametrize('delay',[0,1])
def test_majority_excludes_own_and_needs_twelve_peers(delay):
    from .rules346 import choose
    p,n,run=synthetic(choose,delay)
    p.close[124,:9,1]=99.
    p.market[124,1,3]=101.
    a=run()
    assert [a[k][0]['sell'] for k in 'ABC']==[224,440,440]
    p.market[124,1,3]=np.nan
    p.close[124,9,1]=99.
    b=run()
    assert [b[k][0]['sell'] for k in 'ABC']==[224,224,278]
    assert b['C'][0]['release']==8
    p.close[124,12:,1]=np.nan
    p.market[124,1,3]=99.
    c=run()
    assert c['C'][0]['sell']==224 and c['A'][0]['sell']==440
    assert c['C'][0]['q']==a['C'][0]['q']


@pytest.mark.parametrize('delay',[0,1])
def test364_daytime_alarm_precedes_possible_second_opening(delay):
    from .horizon import conditional
    from .rules364 import option
    p,n,run=synthetic(conditional(option),delay)
    p.daytime=np.zeros_like(n)
    assert run()['A'][0]['sell']==440
    p.daytime[125,0]=True
    p.open[125,0,43+delay]=110.
    x=run()
    assert x['A'][0]['sell']==313+delay and not x['X'][1]['q']
    assert x['B'][0]['sell']==326+delay and x['C'][0]['sell']==316+delay
    p.close[125,0,45]=99.
    assert run()['C'][0]['sell']==440
    p.close[125,0,45]=np.nan
    assert run()['C'][0]['sell']==440
    p.present[125,0,43:52]=False
    assert run()['A'][0]['sell']==322
    n[123,0]=True
    assert run()['A'][0]['sell']==224
