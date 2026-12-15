from itertools import product
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue771 as r


def test_replicates():
    # Unbalanced, skew, independent noise. Include common noise as a latent shift.
    cases=np.array(list(product([0,1],[0,2],[0,0,1],[0,-1])))
    g,h,u,v=cases.T
    z=np.array([[*r.groups([int(a*r.U)]*8+[int(b*r.U)]*8),16,0,1]
                for a,b in zip(g+h+u,g+h+v)])
    fields,_=r.moments(z)
    assert abs(fields['v0']-np.var(g+h))<1e-12
    assert abs(fields['zi0'])<1.e-11 and fields['zr0']>0
    assert fields['v0']>np.var(g)
    assert fields['dv']<0
    assert fields['rank']==1
    assert r.moments(z[:1])[0]['rank']==0


def test_phase():
    a=r.U
    samples=np.array([[*r.groups([int(g*a)]*8+[int(2*g*a)]*8),16,0,1] for g in (0,0,1)])
    f,_=r.moments(samples)
    assert abs(f['zi0'])>1.e-3
    assert f['dropi']>0
    z=np.array([[*r.groups([x]*16),16,0,1] for x in (0,round(a*np.pi))])
    f,ready=r.moments(z)
    assert not ready and f['minimum']<1.e-11
    assert r.moments(z[:0])[0]['few']==0


def test_calendar():
    names=sorted(['IRAO']+['B%02d'%j for j in range(16)])
    days=pd.date_range('2015-01-19',periods=6)
    d=pd.MultiIndex.from_product([days,names],names=['date','ticker']).to_frame(index=False)
    d['rv']=1.+np.arange(len(d))
    d.loc[(d.ticker==names[0])&(d.date==days[3]),'rv']=0
    s=days.to_numpy('datetime64[D]')
    z=r.query(d,s,names)
    assert not z[:2].any()
    assert z[2,:,0].sum()==1 and z[2,-1,0]==1
    assert z[4,:,0].sum()==1 and z[4,0,0]==1
    assert z[4,1,22]==15 and z[4,1,24]==int(s[3].astype(int))
    z0=r.query(d[d.date<days[3]],s[:4],names)
    np.testing.assert_array_equal(z[:4],z0)
    d.loc[d.date>=days[3],'rv']=2.5
    np.testing.assert_array_equal(r.query(d,s,names)[:4],z0)
    assert r.shift(1.,2.)==round(1.e12*np.log(2.))


def test_same_common_signal():
    row=r.groups([int(r.U*k) for k in range(16)])
    assert row[5]==row[1]+row[2]==row[3]+row[4]
    assert row[6]!=row[7]
    assert len(row)==22
