import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import range586 as m


def test_scalar_and_clock():
    r = np.random.default_rng(586)
    o,c = r.integers(10,100,(2,120,51))
    arr = np.array([o,np.maximum(o,c)+2,np.minimum(o,c)-1,c,r.integers(0,100,c.shape)],float)
    valid = r.uniform(size=c.shape)>.2
    out = m.events(arr,valid)
    twin = arr.copy()
    twin[:4] *= 2.
    np.testing.assert_array_equal(out,m.events(twin,valid))
    for u in range(1,len(c)):
        j = [i for i in range(50) if valid[u-1,i] and valid[u,i:i+2].all()]
        n = len(j)
        def share(t):
            v = arr[4,t,j]
            return [round(1.e6*y/sum(v)) for y in v]
        z,body,after = [],[],[]
        for i in j:
            op,h,l,p,_ = arr[:,u,i]
            z.append(round(1.e6*((np.log(p/l)-np.log(h/p))/np.log(h/l))))
            body.append(round(1.e6*(np.log(p/op)/np.log(h/l))))
            after.append(z[-1]*int(np.sign(c[u,i+1]-p)))
        x = [abs(e) for e in z]
        d = [a-b for a,b in zip(share(u),share(u-1))]
        def cov(a,b):
            return sum((n*v-sum(a))*w for v,w in zip(a,b))
        assert out[u-1].tolist()==[sum(body)<0,sum(z)<0,cov(x,d[-1:]+d[:-1])>0,
                                   cov(x,d)>0,sum(after)>0,cov(after,d)>0,True]


def test_constant_and_missing():
    a = np.ones((5,2,4))
    mask = np.ones((2,4),bool)
    def row():
        return m.events(a,mask)[0].astype(int).tolist()
    assert row()==[0]*6+[1]
    a[1,1,1] = 2.
    assert row()==[0,1,0,0,0,0,1]
    a[4,1] = [0,5,0,0]
    assert row()==[0,1,0,1,0,0,1]
    a[4,0] = 0.
    assert row()[-1]==0
    a[4,0] = 1.
    mask[1,2] = False
    assert row()[-1]==0
    mask[:] = False
    assert row()==[0]*7


def test_dates_and_geometry():
    dates = pd.date_range('2015-03-01',periods=35)
    x = pd.DataFrame(dict(date=dates,rv=np.arange(1.,36.),ticker='A'))
    bars = pd.DataFrame(dict(timestamp=np.repeat(dates,4)+pd.to_timedelta([600,610,620,630]*35,unit='min'),
                             open=1.,high=2.,low=1.,close=[1.,2.,1.,1.]*35,volume=1.))
    bars.loc[4*24+1,'high'] = 1.
    assert m.panels(bars,dates)[2]==1
    result = m.history(x,bars)
    assert result[:22,6].sum()==0
    assert result[22,6]==result[27,6]==1 and not result[25,6]
    for i in [3,22,25,29]:
        early = bars.timestamp<dates[i]
        np.testing.assert_array_equal(m.history(x.iloc[:i],bars[early]),result[:i+1])
        other = bars.copy()
        other.loc[~early,'volume'] *= 10.
        other.loc[~early,'close'] = 1.
        np.testing.assert_array_equal(m.history(x,other)[:i+1],result[:i+1])
