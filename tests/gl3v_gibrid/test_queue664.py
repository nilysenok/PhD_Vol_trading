from itertools import product
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue664 as g, screen664 as run


def path(actions):
    a=np.zeros((len(actions)+2,17),dtype=int)
    a[1,1:9]=1
    for j,key in enumerate(actions,2):
        a[j,0]=int(key in (1,3))
        if key in (2,3):
            a[j,1:9]=1
        if key==4:
            a[j,1]=-1
    return np.arange('2014-01-01','2014-01-15',dtype='datetime64[D]')[:len(a)],a


def first(actions,horizon):
    days,states=path(actions)
    all_events,_=g.observe(days,states,list(range(17)),horizon)
    return next(e for e in all_events if e['ticker']==0)


def test_bounds():
    T=4
    for stop in range(T+1):
        for prefix in product(range(4),repeat=stop):
            event=first(prefix,T)
            options=[first(prefix+future,T) for future in product(range(4),repeat=T-stop)]
            for j in range(1,T+1):
                vals=np.array([g.bounds(t,j,T) for t in options])
                want=np.column_stack((vals.min(axis=0)[::2],vals.max(axis=0)[1::2])).ravel()
                np.testing.assert_array_equal(g.bounds(event,j,T),want)
            if stop==T and event['L']:
                assert abs(sum(g.bounds(event,j,T)[4] for j in range(1,T+1))-1.)<1.e-14


def test_replace_before_reading():
    e=first([0,3],4)
    assert e['status']=='replace' and e['L']==0 and e['a']==2
    assert first([1,3],4)['D']==1
    assert first([1,0,1],4)['status']=='exit'
    assert first([0,0,0,1],4)['D']==1
    assert first([0,0,0,0],4)['status']=='limit'


def test_gap():
    assert first([0,4],4)['status']=='gap'
    d,x=path([1,4,2,0,2])
    e,c=g.observe(d,x,list(range(17)))
    own=[a for a in e if a['ticker']==0]
    assert len(own)==2 and own[-1]['origin']==str(d[-1])
    assert own[0]['D']==1
    x[1,0]=1
    e,c=g.observe(d,x,list(range(17)))
    assert c[0]==1
    p=g.breadth(x)
    x[:,0]=0
    np.testing.assert_array_equal(p[:,0],g.breadth(x)[:,0])


def test_hazard():
    from collections import defaultdict
    a=first([1,1,1,1],4)
    b=first([0,2],4)
    b['origin']='other'
    risk=defaultdict(list,{(1,'W'):[a,a,b],(2,'W'):[b]})
    row=list(g.curve(risk,False))
    date=list(g.curve(risk,True))
    assert row[0]['first']==2/3 and date[0]['first']==.5
    assert date[1]['replacement']==.5 and date[2]['left']==0.
    assert np.isnan(row[1]['conditional'])
    del risk[2,'W']
    assert np.isnan(list(g.curve(risk,True))[1]['first'])


def test_break():
    dates=pd.date_range('2014-11-01','2015-03-01')
    frame=pd.DataFrame(dict(date=dates,rv=1.,ticker='IRAO'))
    k=dates.get_loc('2015-01-20')
    frame.loc[k+23,'rv']=1.+2.e-12
    a=g.indicators(frame,dates.to_numpy('datetime64[D]'),['IRAO'])
    assert (a[:22]==-1).all() and (a[k:k+23]==-1).all()
    assert a[k-1,0]==0 and a[k+23,0]==1


def test_future():
    days=pd.bdate_range('2014-06-02','2016-01-28')
    rng=np.random.default_rng(664)
    frame=pd.DataFrame(dict(ticker=np.repeat(list('ABCDEFGHIJKLMNOPQ'),len(days)),
        date=list(days)*17,rv=rng.lognormal(size=17*len(days))))
    a=run.scan(frame,2016,'full')
    changed=frame.copy()
    changed.loc[changed.date.dt.year==2016,'rv']=1.e-6
    for other in (changed,frame[frame.date.dt.year<2016]):
        b=run.scan(other,2016,'full')
        for k in a:
            pd.testing.assert_frame_equal(pd.DataFrame(a[k]),pd.DataFrame(b[k]),check_exact=True)
