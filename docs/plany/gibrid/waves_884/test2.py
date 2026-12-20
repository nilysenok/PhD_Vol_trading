"""Reproducible eligibility, timing, cross-sectional invariance and release checks."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from . import bars, model2, verify2, rawcheck, test, experiment as run


def fake(tag,x,s):
    rng=np.random.default_rng(s[0].astype(int))
    data=x.copy()
    fields=[f'z{i}' for i in range(16)]+['lag','age','pre','r5','r22']
    for k in fields:
        data[k]=rng.random(x['L_J'].shape)
    mask=data['z15']<.15
    mask[0]=True
    mask[1,1:]=True
    for k in fields:
        data[k][mask]=0
    data['z15']=(~mask).astype(float)
    return data


def check():
    rng=np.random.default_rng(954)
    dates=pd.date_range('2014-12-01',periods=115)
    stamps=[d+pd.Timedelta(minutes=600+i*10) for d in dates for i in range(51) if rng.random()>.04]
    px=np.exp(np.cumsum(rng.normal(0,.01,len(stamps))))
    raw=pd.DataFrame(dict(timestamp=stamps,open=px,close=px))
    days,z=bars.extract(raw,'IRAO')
    bars.check_pair(days,z,rawcheck.extract(raw,'IRAO'))
    data=bars.project(days,z,days)
    for i,day in enumerate(days):
        if i:
            row=bars.project(days[:i],z[:i],days[i:i+1])[0]
            np.testing.assert_array_equal(data[i],row)
        if data[i,15]==1:
            assert i>=24 and (z[i-24:i,0]>0).all()
            np.testing.assert_array_equal(data[i,:16],z[i-1])
            np.testing.assert_allclose(data[i,16:18],[z[i-6:i-1,0].mean(),z[i-23:i-1,0].mean()])
    assert not data[days==np.datetime64('2015-01-21')].any()
    assert data[-1,15]==1
    with TemporaryDirectory() as folder,patch.object(run.source,'read',test.fake),patch.object(bars,'augment',fake):
        p,u,locks=run.issue(2,Path(folder),({k:{} for k in run.schedule()},),model2,verify2,934)
        assert not u and len(p)==54
    for x,_,_,f,g in p.values():
        np.testing.assert_allclose(f[:,:,0][:,0],x['L_J'][0,0])
        np.testing.assert_allclose(f[974-934]*f[975-934]/x['L_J'],f[938-934])
        np.testing.assert_allclose(f[981-934]*f[983-934]/x['L_J'],f[982-934])
    print('PASS 115 cut dates, 54 blocks, missing and algebraic tests')


if __name__=='__main__':
    check()
