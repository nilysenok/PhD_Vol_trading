import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue726 as g,pair591 as p


def test_laws():
    laws={r['law']:r for r in g.theory()}
    assert laws['L']['A']==laws['M']['B']==0.
    np.testing.assert_allclose([laws[k]['H'] for k in 'ELM'],
                               [np.sqrt(np.pi)/2,np.exp(-7/72),12/13])
    for k in 'ELMPN':
        sig=g.law_moments(k)
        assert abs(sig[0]-1.)<1.e-14
        for c in [0.2,1.,2.]:
            x=g.POWERS
            mixture=np.exp(-np.outer([0.3,1.8],x*(1-x))/2).mean(0)
            a=g.outputs(sig*mixture*c**x)
            b=g.outputs(sig)
            np.testing.assert_allclose(a[:4],b[:4]+np.log(c),atol=1.e-13)
            np.testing.assert_allclose(a[4:6],b[4:6],atol=1.e-13)
            assert a[-1]<b[-1]


def test_constant():
    r=np.full((3,1),2.)
    t=np.arange('2016-01-01','2016-01-04',dtype='datetime64[D]')[:,None]
    for x in g.parts(r,t,['x']):
        assert abs(x['Hmin']-1)<1.e-12
        assert abs(x['B'])<1.e-12 and abs(x['Amax'])<1.e-12
    with pytest.raises(ValueError):
        list(g.parts(r[:1],t[:1],['x']))


def test_dates():
    r=np.array([[0.,2.],[1.,15.],[3.,5.],[4.,np.nan]])
    t=np.arange('2016-02-01','2016-02-05',dtype='datetime64[D]')[:,None]+np.arange(2)
    a,b,pool=list(g.parts(r,t,['a','b']))
    assert a['zeros']==1 and b['zeros']==0 and pool['n']==6
    brute=[]
    for day in np.unique(t[r>0]):
        keep=(r>0)&(t!=day)
        brute.append(np.mean([g.outputs(np.mean(r[keep[:,j],j,None]**g.POWERS,0))
                             for j in range(2)],0))
    for j,k in enumerate(['A','B','H'],4):
        np.testing.assert_allclose([pool[k+'min'],pool[k+'max']],
                                   [np.min(brute,0)[j],np.max(brute,0)[j]],atol=1.e-12)


def test_timing():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2015-03-01',periods=69)
    data=pd.concat([pd.DataFrame(dict(date=d,ticker=name,rv=np.arange(len(d))+1.,jump=0.))
                    for name in names])
    query=d[28:31].to_numpy('datetime64[D]')
    old=p.query(data,query,names)['t']
    changed=data.copy()
    changed.loc[changed.date>=d[31],'rv']=1000.
    for frame in [data[data.date<d[31]],changed]:
        np.testing.assert_array_equal(old,p.query(frame,query,names)['t'])
    for h in (1,5,22):
        y,v=p.labels(data,query,names,h)
        assert np.all(v==query[:,None]+h)
        short,_=p.labels(data[data.date<d[30+h]],query,names,h)
        np.testing.assert_array_equal(short[:2],y[:2])
        assert np.isnan(short[-1]).all()
