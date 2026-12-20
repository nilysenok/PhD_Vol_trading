

"""Synthetic tests of decisions at the boundary before the evening entry."""
import numpy as np
from book import FIELDS
from .rules329 import ownership,common_dates
from .verify_prior import before


def test_decision_is_before_51_even_if_execution_delayed():
    x=np.zeros(1,dtype=FIELDS)
    x['day'],x['j'],x['q']=1300,2,1
    for buy,sell,active in [(50,51,True),(51,52,False),(49,50,False),(49,51,True),(49,52,True)]:
        x['buy'],x['sell']=buy,sell
        for k in 'AY':
            use=ownership(x,k,1)
            assert ((1300,2) in use)==active
            assert before(x,k,1300,2,1)==use.get((1300,2),-1)
    x['q']=0
    x['buy']=44
    x['sell']=-1
    assert not ownership(x,'B',1) and not ownership(x,'Y',1)
    assert list(ownership(x,'C',1))==[(d,2) for d in range(1300,1305)]


def test_later_entry_or_exit_does_not_change_prior_veto():
    x=np.zeros(2,dtype=FIELDS)
    x['day']=[1000,1005]
    x['buy'],x['sell'],x['q']=44,224,1
    def past(key):
        return {p:d for p,d in ownership(x,key,1).items() if p[0]<=1002}
    orig={k:past(k) for k in 'ABCY'}
    x['day'][1],x['q'][1],x['sell'][1]=1008,0,-1
    x['sell'][0]=3*54+1
    for k in orig:
        assert past(k)==orig[k]
        assert before(x,k,1002,0,1)==1000
    y=x[:1].copy()
    y['day'],y['buy'],y['sell']=1003,51,224
    assert common_dates(x,y)==1
    assert before(x,'Y',1003,0,1)==-1 and before(x,'B',1003,0,1)==1000


def test_calendar_excludes_not_yet_settled_pair_and_future_cash():
    from .rules330 import settled,decision
    years=np.repeat([2016,2017,2018],12)
    a=np.zeros(7,dtype=FIELDS)
    a['day']=[0,1,2,3,4,9,13]
    a['sell']=224
    a['buy']=46
    a['net']=[7,8,2,4,1,500,600]
    a['q']=1
    b=a.copy()
    b['sell']=62
    b['net']=0
    data=settled(years,dict(B=(a,b)))
    assert decision(data,'B',2017,0,10)==(5,3)
    a['net'][-2:]=-900
    data=settled(years,dict(B=(a,b)))
    assert decision(data,'B',2017,0,10)==(5,3)
    assert decision(data,'B',2018,0,10)==(1,0)


def test_lag_price_tie_and_exact_fifth_excludes_current_issuer():
    from .rules330 import settled,decision,prepare
    from types import SimpleNamespace
    y=np.full(26,2018)
    a=np.zeros(12,dtype=FIELDS)
    a['q'],a['sell'],a['buy'],a['o']=1,224,10,100.
    a['buy'][10]=16
    a['j'][11]=1
    b=a.copy()
    b['o'][:3]=[100.5,100.51,100.51]
    data=settled(y,dict(C=(a,b)))
    assert decision(data,'C',2019,1,15)==(10,2)
    p=SimpleNamespace(first=0,annual={('C',0,1):(10,2)},entries={'C':np.full((1,2),15)})
    row=dict(day=0,j=1)
    prepare(p,'C',row,None,None)
    assert not row['effective']


def test_status_adapter_recovers_counts_and_cents_with_missing_status():
    from .verify import order_totals
    from .verify_wait import protect
    from types import SimpleNamespace
    from book import Scenario
    import pytest
    cfg=Scenario()
    p=SimpleNamespace(first=0)
    mask=np.array([[True]])
    protect(p,{},(mask,mask,[]),'',None,{})
    b=np.zeros(2,dtype=FIELDS+[('guard','f8'),('posted','i8')])
    b['status']=['guard','carry']
    b['debit'][1]=1234563
    a=dict(status=dict(guard=1,carry=1),orders=2,fill_requested=1234563/(cfg.reserve*2))
    t=order_totals({},a,cfg)
    assert t==dict(refused=1,no_open=0,unposted=0,debit=12345.63)
    p.proof('A',b,t)
    a['status']['guard']=2
    with pytest.raises(AssertionError):
        p.proof('A',b,order_totals({},a,cfg))


def test_only_past_sales_with_a_stable_tie_break_and_expired_orders():
    from .rules331 import history
    from book import Scenario
    x=np.zeros(8,dtype=FIELDS)
    x['day']=[0,5,10,15,20,20,20,25]
    x['j']=[0,0,0,0,0,1,2,0]
    x['buy'],x['sell'],x['q']=11,224,1
    x['status'][:2]='guard'
    x['q'][:2]=0
    x['debit']=[0,0,1,2,3,4,5,6]
    x['over_out'][4:7]=True
    x['sell'][4]=225
    choose=history(x,Scenario(delay=1))
    assert choose('A',24,0,16)==(2,3)
    assert choose('B',24,0,10)==(4,2)
    assert choose('C',24,0,10)==(2,0)
    assert choose('A',25,0,16)==(5,15)
    assert choose('B',25,0,10)==(5,2)
    assert choose('C',25,0,10)==(3,3)
    assert choose('C',25,0,16)==(0,0)
    x['debit'][7]=5000
    assert history(x,Scenario(delay=1))('A',29,0,10)==(5,15)
    x['over_out'][5]=False
    assert history(x,Scenario(delay=1))('C',30,0,10)==(3,2)
