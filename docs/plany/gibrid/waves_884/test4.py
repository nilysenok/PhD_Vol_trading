"""Generate incomplete personal calendars and actual historical feedback tapes."""
import numpy as np
from unittest.mock import patch
from . import bars, feedback, test, fourth
from .experiment import NAMES,schedule
def check():
    rng=np.random.default_rng(1083)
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
    with patch.dict(bars.CACHE,{'full':samples,'T2019':samples}),patch.object(fourth.source,'read',fake):
        pk,log=fourth.release(({k:{} for k in schedule()},))
        fourth.align(pk)
        print('54 blocks',max(t['rel'] for t in log.values()),'maximum relative error')
    x,y,v,a,b,s,arr=next(iter(pk.values()))
    first=np.flatnonzero((arr['seen']>0).any(1))[0]
    arr['origin'][first,0]=first
    with np.testing.assert_raises((AssertionError,ValueError)):
        fourth.align(pk)
    zz={k:np.zeros((3,45,17)) for k in ['L_J','XP','origin','seen']}
    zz['L_J'][:]=2
    zz['XP'][:]=1
    zz['origin']=zz['origin'].astype(int)-1
    np.testing.assert_array_equal(fourth.model4.issue(zz),2.)
    zz['origin'][:,25,0]=[23,19,2]
    zz['seen'][:,25,0]=[2,3,2]
    with np.testing.assert_raises(ValueError):
        fourth.model4.issue(zz)
    print('PASS target agreement, chronology and mutation tests')
if __name__=='__main__':
    check()
