import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import mark533 as m


def test_last():
    x = np.r_[np.ones(22),2.,2.,2.,3.,np.nan,1.]
    prev,y = m.event(x)
    np.testing.assert_array_equal(y[22:],[3,2,0,1,4,4])
    assert prev[22]==2 and prev[23]==1
    for t in range(22,len(x)):
        np.testing.assert_array_equal(m.event(x[:t])[1],y[:t])
        np.testing.assert_array_equal(m.event(np.r_[x[:t],0.])[0],prev[:t+1])


def test_identity():
    rng = np.random.default_rng(42)
    for n in (0,1,400):
        f,p,info = m.calibrate(rng.lognormal(size=n),rng.integers(6,size=n),rng.integers(5,size=n))
        assert np.all(f>0) and np.all(p[:,:2]<1)
        if n==0:
            np.testing.assert_allclose(f,1.)


def test_past_only():
    dates = pd.date_range('2015-03-01',periods=60)
    ticks = [d+pd.Timedelta(minutes=600+10*j) for d in dates for j in range(51)]
    a = pd.DataFrame(dict(timestamp=ticks,volume=np.random.default_rng(0).random(len(ticks)),close=2.))
    b = m.movement(a,dates)
    assert np.isfinite(b[-1])
    early = a.timestamp<dates[45]
    np.testing.assert_array_equal(b[:45],m.movement(a[early],dates[:45]))
    np.testing.assert_array_equal(b[:45],m.movement(a.assign(volume=a.volume.where(early,6)),dates)[:45])


def test_maturity():
    rng = np.random.default_rng(3)
    a = pd.MultiIndex.from_product([list('ABCDEFGHIJKLMNOPQ'),pd.date_range('2014-06-01',periods=105)],names=m.KEY).to_frame(index=False)
    x = m.day.design(a.assign(rv=rng.lognormal(size=len(a))))
    x['speed'] = 0.
    x['state_id'] = rng.integers(6,size=len(x))
    x['transport'] = rng.random(len(x))
    z = m.day.labels(x).merge(x[m.KEY+m.FEATURES[1:]],on=m.KEY)
    z['mark'] = rng.integers(5,size=len(z))
    cut = pd.Timestamp('2014-08-03')
    def at(g):
        model = m.fit((x,g,None),cut)
        return np.vstack([m.adjust(x[x.date==cut],h,model)[0] for h in m.day.HS])
    orig = at(z)
    np.testing.assert_array_equal(orig,at(z[z.tp<cut]))
    np.testing.assert_array_equal(orig,at(z.assign(mark=z.mark.where(z.tp<cut,0),y=z.y.where(z.tp<cut,1e9))))
