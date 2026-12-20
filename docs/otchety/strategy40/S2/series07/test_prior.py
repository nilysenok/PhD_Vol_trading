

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
