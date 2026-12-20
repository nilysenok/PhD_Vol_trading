import numpy as np
from .test_prices import shock
from .rules401 import calendars,overlap
from .verify_external import overlap as audit


def test401_yesterday():
    p=shock()
    p.close[70:120,0,45]=np.arange(50)+100.
    def status():
        return ''.join(k for k,m in calendars(p).items() if m[120,0])
    assert status()=='AT'
    p.close[120,0,45]=10.
    assert status()=='AT'
    p.close[119,0,45]=125.
    assert status()=='BT'
    p.close[119,0,45]=90.
    assert status()=='CT'
    p.close[70,0,45]=np.nan
    assert status()=='T'


def test401_intervals():
    p=shock()
    a=np.array([(8,1,10,16,2,200)],dtype=[(k,'i4') for k in ('day','j','buy','sell','q','net')])
    x=a.copy()
    for d,b,s,n in ((8,16,20,0),(8,15,20,1),(7,45,64,0),(7,45,65,1),(7,45,70,6)):
        x['day'],x['buy'],x['sell']=d,b,s
        ans=overlap(p,a,x)
        assert np.array_equal(ans,audit(p,a,x))
        assert list(ans[0])==[6,n,int(n>0),2 if n else 0,0 if n else 2]


def test402_relative():
    from types import SimpleNamespace
    from .rules402 import calendars
    p=shock()
    a=np.ones_like(p.close[:,:,0])
    src=SimpleNamespace(scale=a,shock=-2.5*a,signal=a<0)
    def selected():
        return ''.join(k for k,t in calendars(p,src).items() if t[120,0]==10)
    assert selected()=='TC'
    src.shock[118:120,0]=-2.51
    assert selected()=='TCB'
    src.signal[120,0]=True
    assert selected()=='TCB'
    p.market[120,6,3]=np.nan
    assert selected()=='TB'
    p.market[120,6,3]=100.
    p.close[119,0,45]=101.
    src.signal[119:121,0]=[True,False]
    assert selected()=='TA'
