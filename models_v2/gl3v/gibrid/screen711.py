"""K714. Logical bounds from reports available at each historical cutoff."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue687 as prev, queue711 as g, queue704

DIR=ROOT/'early_711'


def branch(tag,yr,panel):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    raw=g.quantized(panel,axis,names)
    h,x=g.before(raw,axis.searchsorted(days))
    annual=list(g.annual(tag,yr,days,names,x))
    rows=[]
    support=[]
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        hist=days<start
        ask=(days>=start)&(days<=end)
        for t in (np.flatnonzero(ask)[0],np.flatnonzero(ask)[-1]):
            use=axis<days[t]
            d=g.quantized(panel[panel.date<pd.Timestamp(days[t])],axis[use],names)
            a,z=g.before(d,np.array([len(d)]))
            np.testing.assert_array_equal(a[0],h[t])
            np.testing.assert_array_equal(z[0],x[t])
        v,_=prev.calendar(panel.loc[panel.date<pd.Timestamp(start),['date','ticker']],names,
                          days[hist],start,False)
        past=axis<start
        for j,horizon in enumerate(prev.H):
            vt=v[:,:,j]
            y=g.labels(raw[past],axis[past],h[hist],vt)
            for k,letter in enumerate(g.CHANNELS):
                key=dict(branch=tag,block=str(b),h=horizon,channel=letter)
                flags=x[:,:,[0,k+1]]
                z=y[:,:,[0,k+1]]
                early=flags[hist]
                for i,name in enumerate(names):
                    mask=~np.isnat(vt[:,i])
                    rows.append(dict(**key,ticker=name,
                                     **g.frequency(early[mask,i],z[mask,i],vt[mask,i])))
                support.extend(g.support(key,names,vt,early,z,flags[ask]))
    return annual,rows,support


def run(check):
    guard(711,check,711)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue711.py'],check=True)
    records,stats,ready=[],[],[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        a,b,c=branch(tag,yr,source(f'{yr}-12-31'))
        records.extend(a)
        stats.extend(b)
        ready.extend(c)
    annual,rows,support=map(pd.DataFrame,(records,stats,ready))
    gate=pd.DataFrame([dict(channel=k,mode=m,**r) for k in g.CHANNELS for m in g.MODES
                       for r in queue704.decisions(support[(support.channel==k)&(support['mode']==m)])])
    if list(map(len,(annual,rows,support,gate)))!=[102,2754,5508,36]:
        raise ValueError('coverage')
    DIR.mkdir(exist_ok=True)
    for name,frame in [('annual',annual),('rows',rows),('support',support),('gate',gate)]:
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
        raise ValueError('bounds only')
    run('--check' in sys.argv)
