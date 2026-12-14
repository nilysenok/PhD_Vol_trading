import subprocess
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import krug366_368 as m


@pytest.mark.parametrize('high',[False,True])
def test_tail(high):
    p = pd.DataFrame(dict(ticker=['A','A','B','B'],early_group=[0,1,0,1],
                          B=1.,y=[9.,1.,15.,8.] if high else [8.,1.,7.,8.]))
    item = m.fit(p)
    assert item['high']==2*high
    assert item['excess']==4*high
    t = m.means(p,item)
    if high:
        assert t[0,1,1]<t[0,1,2] and t[2,1,1]>t[2,1,2]
    else:
        np.testing.assert_array_equal(t[:,:,0],t[:,:,2])
    for j in range(3):
        assert not m.channels(t,j,False).any()
        x = m.channels(t,j,True)
        np.testing.assert_allclose(np.exp(x.sum(axis=1)),t[:,1,j]/t[:,0,j],rtol=1e-14)
        t = t.copy(); t[:,1,:]=t[:,0,:]
        assert not m.channels(t,j,True).sum(axis=1).any()
        t = m.means(p,item)


@pytest.mark.parametrize('fail',[1,2])
def test_stop(monkeypatch,fail):
    calls=[]
    def mock(cmd,check):
        assert check
        calls.append(cmd)
        if len(calls)==fail:
            raise subprocess.CalledProcessError(1,cmd)
    monkeypatch.setattr(m.subprocess,'run',mock)
    with pytest.raises(subprocess.CalledProcessError):
        m.preflight()
    assert len(calls)==fail
