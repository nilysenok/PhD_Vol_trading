import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug390_392 import paths,risks,phases


def test_separate():
    q = pd.DataFrame(dict(normal=[5.],normal0=1.,prob0=.25,prob=.5,sizeJ0=2.,sizeJ=4.))
    for k,end in [('P5',2.),('P22',3.),('P63',2.)]:
        t = paths(q,k)
        np.testing.assert_array_equal(t,[[1.5,1.5,1.5 if k=='P63' else 2.,end]])
        np.testing.assert_array_equal(t,paths(q.assign(normal=1.),k))


def test_same_phase():
    d = pd.date_range('2015-04-01',periods=20)
    p = pd.DataFrame(dict(ticker='A',date=d,tp=d+pd.Timedelta(days=2),rv=1.,H152_P22=1.,
                          C=1.,M=1.,w=0.,L=1.,f_harj=1.,D=0.))
    a = pd.DataFrame({'A':np.arange(20)%2},index=d)
    q = phases(p,1,[a,a,-a])
    j = a.A.to_numpy()*.5
    past = risks(q,j,390)
    alt = risks(q,np.where(p.tp>=d[11],.1,j),390)
    for k,v in risks(q,j*0,390).items():
        assert not v.B.any()
        assert not past[k].x1.any()
        np.testing.assert_array_equal(past[k].gC,q.gC)
        np.testing.assert_array_equal(past[k].B[:12],alt[k].B[:12])
    assert not past['P5'].x3.any()
    assert not past['P63'].x2.any()
    np.testing.assert_array_equal(past['P22'].x2,past['P5'].x2)
