"""K715. Early-only Brier envelopes for market events."""
import subprocess
import sys
import numpy as np
import pandas as pd
from hashlib import sha256
from . import queue687,queue711,queue712 as g
from .screen591 import ROOT,guard,source
from .screen686 import blocks

DIR=ROOT/'early_712'
LOCK=dict(annual='e63ba9bdb01d576580a84cf56eb36592a837f691d52234e439d93faf19e1dfe3',
          rows='1895533d291cf24b242253999c61ee6cb007c1c00c8e53e47c2ee4828ef3d431',
          support='6a27980f76383b011aaf6c4fcad1d6a1ac1e11386b92d9468bbb9bde0b13b65f',
          gate='8d7609bb9c8b2e2c31943f615e99f479e6219b9fd24e28d6b2bb59f97fb35d45')


def preflight():
    parent=ROOT/'early_711'
    for name,want in LOCK.items():
        if sha256((parent/(name+'.csv')).read_bytes()).hexdigest()!=want:
            raise ValueError('input '+name)
    ok=pd.read_csv(parent/'gate.csv').query("mode=='bounds'").passed
    if len(ok)!=18 or not (ok==1).all():
        raise ValueError('support')


def branch(tag,yr,panel):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    raw=queue711.quantized(panel,axis,names)
    _,x=queue711.before(raw,axis.searchsorted(days))
    results,people,dates=[],[],[]
    for b in blocks(yr):
        start=np.datetime64(b.start_time,'D')
        end=np.datetime64(b.end_time,'D')+1
        hist=days[days<start]
        ask=(days>=start)&(days<end)
        s=days[ask]
        model=g.train(panel,names,hist,start)
        current=x[ask]
        issued={jk:g.issue(m[2],current[:,:,jk[1]]) for jk,m in model.items()}
        for ix in [0,-1]:
            ref=g.stripped(panel,names,hist,start,s[ix])
            for jk in issued:
                np.testing.assert_array_equal(issued[jk][ix],ref[jk])
        v,check,z=g.prefix(panel,names,s,end)
        np.testing.assert_array_equal(current,check)
        for (j,k),m in model.items():
            key=dict(branch=tag,block=str(b),h=queue687.H[j],channel=queue711.CHANNELS[k-1])
            row,group,detail=g.score(key,names,v[:,:,j],current[:,:,k],z[j][:,:,k],m)
            if row['forecast_sha']!=sha256(issued[j,k].astype('<f8').tobytes()).hexdigest():
                raise ValueError('changed forecast')
            results.append(row)
            people.extend(group)
            dates.extend(detail)
    return results,people,dates


def decisions(summary):
    for (h,ch),r in summary.groupby(['h','channel']):
        row=dict(h=h,channel=ch)
        ok=True
        for tag,yr in [('full',2016),('T2019',2018)]:
            data=r[r.branch==tag]
            out=data[data.block==str(yr)].iloc[0]
            wins=int(data.win.sum()-out.win)
            ok=ok and wins>=3*(yr-2015) and out.win==1 and out.names>=9
            row.update({'wins'+str(yr):wins,'outer'+str(yr):int(out.win),'names'+str(yr):int(out.names)})
        yield dict(**row,passed=int(ok))


def run(check):
    guard(711,check,712)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue712.py'],check=True)
    preflight()
    data=[branch(tag,yr,source(f'{yr}-12-31')) for tag,yr in [('full',2016),('T2019',2018)]]
    summary,names,daily=[pd.DataFrame(a+b) for a,b in zip(*data)]
    gate=pd.DataFrame(decisions(summary))
    if (len(summary),len(names),len(daily),len(gate))!=(162,2754,summary.dates.sum(),9):
        raise ValueError('coverage')
    DIR.mkdir(exist_ok=True)
    for name,frame in [('summary',summary),('names',names),('daily',daily),('gate',gate)]:
        payload=frame.to_csv(index=False).encode()
        dst=DIR/(name+'.csv')
        if check:
            if dst.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with dst.open('xb') as f:
                f.write(payload)
        print(name,len(payload),sha256(payload).hexdigest())
    print(gate.to_string(index=False))


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('development only')
    run('--check' in sys.argv)
