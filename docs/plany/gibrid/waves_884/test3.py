"""Generate incomplete personal calendars and actual historical feedback tapes."""
import numpy as np
from unittest.mock import patch
from . import bars, feedback, test, third
from .experiment import NAMES,schedule
def check():
    rng=np.random.default_rng(1033)
    dates=np.arange('2014-06-09','2018-12-31',dtype='datetime64[D]')
    samples={}
    for i,name in enumerate(NAMES):
        d=dates if i==0 else dates[rng.random(len(dates))>.063]
        rows=rng.random((len(d),16))
        rows[:,0]*=.0005
        samples[name]=(d,rows)
    def fake(key,m,*args):
        x,s,_,_=test.fake(key,m)
        y=np.full(x['L_J'].shape,np.nan)
        v=np.full(y.shape,np.datetime64('NaT','D'))
        for col,name in enumerate(NAMES):
            days,rv=samples[name]
            for t,day in enumerate(s):
                j=days.searchsorted(day)
                if j+m['h']<len(days) and days[j]==day:
                    v[t,col]=days[j+m['h']]
                    y[t,col]=rv[j+m['h'],0]
        return x,s,y,v
    with patch.dict(bars.CACHE,{'full':samples,'T2019':samples}),patch.object(third.source,'read',fake):
        pk,log=third.release(({k:{} for k in schedule()},))
        third.align(pk)
        print('54 blocks',max(t['rel'] for t in log.values()),'maximum relative error')
    x,y,v,a,b,s,arr=next(iter(pk.values()))
    first=np.flatnonzero((arr['seen']>0).any(1))[0]
    arr['origin'][first,0]=first
    with np.testing.assert_raises(ValueError):
        third.model3.issue({**x,**arr},s,1,[])
    with np.testing.assert_raises((AssertionError,ValueError)):
        third.align(pk)
    print('PASS chronological alignment and mutation tests')
if __name__=='__main__':
    check()
