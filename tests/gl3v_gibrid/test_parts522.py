import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid import parts522 as m


def example():
    return pd.DataFrame(dict(timestamp=pd.to_datetime(['2015-01-02 18:50']+
        ['2015-01-05 '+t for t in ['09:50','10:00','12:00','16:00','18:50','19:00']]+
        ['2015-01-06 10:00']),open=[1.,2.,1.,1.,1.,1.,1.,2.],
        close=[1.,1.,2.,4.,2.,1.,2.,4.]))


def test_segments():
    bars = example()
    p = m.decompose(bars)
    assert len(p)==2
    a = np.log(2)**2
    q = p.iloc[0]
    np.testing.assert_allclose(q[['am','mid','pm','outside','total','boundary']],a*np.array([1,1,2,1,5,0]))
    assert q.g==-q.a
    assert p.iloc[1].boundary==a
    raw = p[['total','am','mid','pm']].set_axis(['rv','rv_morning','rv_midday','rv_evening'],axis=1)
    r,issues = m.compare(raw,p)
    assert not len(issues)
    assert r['cross']==0 and r['no_cross']==1 and r['err_three']==1 and r['err_day']==1
    assert m.compare(raw.iloc[:1],p)[0]['extra']==1


def test_prefix():
    a = example()
    p = m.decompose(a).iloc[:1]
    pd.testing.assert_frame_equal(p,m.decompose(a.iloc[:-1]),check_exact=True)
    a.loc[7,'close'] = 1e5
    pd.testing.assert_frame_equal(p,m.decompose(a).iloc[:1],check_exact=True)
    pd.testing.assert_frame_equal(p,m.decompose(a.assign(close=a.close*32,open=a.open*32)).iloc[:1])


def test_guard():
    a = example()
    for b in (a.iloc[::-1],pd.concat([a,a]),a.assign(open=0.)):
        with pytest.raises(ValueError):
            m.decompose(b)
    with pytest.raises(ValueError):
        m.read('XX','invalid')
