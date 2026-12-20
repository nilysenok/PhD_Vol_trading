import numpy as np
import pytest
from series07.at_open import mixed
from .test_prices import Scenario,shock


@pytest.mark.parametrize('delay',[0,1])
def test394_common_order_before_price(delay):
    from .rules394 import construct,GROUPS,overlap
    from .verify_impulse import shared
    p=shock()
    n=np.zeros(p.close.shape[:2],bool)
    n[120,0]=True
    def run():
        z=np.zeros_like(n,float)
        return mixed(p,construct(p,z,z,n,n),Scenario(delay=delay),GROUPS)
    b=run()
    a=b['A'][0]
    assert a['sell']==b['N'][0]['buy']==46+delay
    assert b['B'][0]['sell']==51+delay and b['C'][0]['sell']==100+delay
    r=overlap(p,b['A'],b['N'])
    assert r[0,2,0]==1 and r[0,3,0]==0
    assert np.array_equal(r,shared(p,b['A'],b['N']))
    p.open[120,0,46+delay]=100.
    p.close[121,0,1]=np.nan
    x=run()
    assert x['N'][0]['status']=='guard'
    assert x['A'][0]['trigger']==a['trigger'] and x['A'][0]['sell']==a['sell']
    assert x['C'][0]['sell']==62 and x['C'][0]['morning']==-1


def test395_prior_peers():
    from .rules395 import rules
    p=shock()
    def choices():
        rules(p)
        return ''.join(k for k in 'ABCT' if p.entries[k][120,0]==10)
    p.close[120,1:9,9]=101.
    p.close[120,9:,9]=99.
    assert choices()=='AT'
    p.close[120,9,9]=100.
    p.market[120,9,3]=101.
    assert choices()=='BCT'
    p.market[120,10:,3]=75.
    assert choices()=='BCT'
    p.market[120,6,3]=np.nan
    assert choices()=='CT'
    p.close[120,16,2]=np.nan
    assert choices()=='T'


@pytest.mark.parametrize('delay',[0,1])
def test396_sector(delay):
    from .rules396 import calendar,rules,GROUPS
    p=shock()
    p.close[120,2,9:]=98.
    p.open[120,2,10:]=98.
    p.close[120,[3,11],8:10]=99.
    def arms():
        return ''.join(k for k,a in calendar(p).items() if a[120,2]==10)
    assert arms()=='ABCT'
    p.close[120,3,9]=98.
    assert arms()=='T'
    p.close[120,3,9]=99.
    p.present[120,11,8]=False
    assert arms()=='AT'
    cfg=Scenario(delay=delay)
    a=mixed(p,rules(p),cfg,GROUPS)
    assert a['A'][0]['peer']==3 and a['U'][0]['peer']==2
    assert a['U'][0]['status']=='guard'
    p.open[120,3,10+delay]=99.
    b=mixed(p,rules(p),cfg,GROUPS)
    assert b['U'][0]['q'] and b['T'][0]['net']==a['T'][0]['net']


def test397_order():
    from .rules397 import calendar
    p=shock()
    p.close[120,[2,3],12]=98.
    p.close[120,4,15]=98.
    p.close[120,0,18]=95.
    def selected():
        return {k:np.flatnonzero(a[120]).tolist() for k,a in calendar(p).items()}
    assert selected()==dict(A=[0],B=[4],C=[],T=[0,2,3,4])
    p.close[120,0,13]=100.
    assert selected()['C']==[4]
    p.close[120,0,12]=100.
    assert selected()['C']==[2,3]
    p.close[120,2,8]=np.nan
    p.present[120,2,8]=False
    assert selected()['C']==[3] and selected()['B']==[4]
    p.close[120,5,9]=98.
    assert selected()==dict(A=[],B=[3,4],C=[],T=[0,3,4,5])


def test398_observed_shares():
    from .rules398 import calendar
    p=shock()
    def arms():
        return ''.join(k for k,a in calendar(p).items() if a[120,0]==10)
    p.volume[120,0,1:7]=10.
    p.volume[120,0,7:10]=[15.,10.,5.]
    assert arms()=='T'
    p.close[120,0,7:9]=[99.,98.25]
    assert arms()=='BTU'
    p.volume[120,0,7:10]=[2.,3.,4.]
    assert arms()=='ACTU'
    p.close[120,0,8]=98.5
    p.volume[120,0,10:]=1.
    assert arms()=='ATU'
    p.volume[120,0,6]=0.
    assert arms()==''


def test399_predicates():
    from .rules399 import rules
    p=shock()
    def arms():
        rules(p)
        return ''.join(k for k in 'ABCT' if p.entries[k][120,0]==10)
    p.close[120,0,1:7]=[100.,101.,100.,101.,100.,101.]
    assert arms()=='T'
    p.close[120,0,1:7]=[100.,101.,100.,102.,100.,102.]
    p.close[120,0,9]=97.
    p.low[120,0,9]=96.
    assert arms()=='AT'
    p.high[120,0,9]=99.
    p.close[120,0,9]=97.1
    assert arms()=='BT'
    p.close[120,0,1:7]=[100.,100.1,100.3,100.4,100.6,100.7]
    p.close[120,0,10:]=50.
    assert arms()=='ABCT'


def test400_predicates():
    from .rules400 import rules
    p=shock()
    def arms():
        rules(p)
        return ''.join(k for k in 'ABCT' if p.entries[k][120,0]==10)
    p.close[120,0,7:13]=[101.,101.,101.,101.,101.,101.5]
    p.open[120,0,13]=101.
    p.close[120,0,15]=99.
    def selected():
        rules(p)
        return ''.join(k for k in 'ABCT' if p.entries[k][120,0]==16)
    assert selected()=='ACT'
    p.close[120,0,1]=101.
    p.close[120,0,16:]=50.
    assert selected()=='CT'
    p.close[120,0,1:7]=102.
    assert selected()=='BT'
    p.close[120,0,1]=np.nan
    p.present[120,0,1]=False
    assert selected()=='T'
