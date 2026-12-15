"""K717. Diagnostic moments only, never price or classify a held-out year."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue687 as prev,queue711,queue714 as g,queue704,screen712

DIR=ROOT/'early_714'


def branch(tag,yr,panel):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    raw=queue711.quantized(panel,axis,names)
    h,x,slots=g.measure(raw,axis.searchsorted(days))
    annual=list(g.annual(tag,yr,days,names,h,x,slots))
    rows=[]
    support=[]
    periods=[('past',b) for b in blocks(yr)]+[('year',pd.Period(str(y),freq='Y')) for y in range(2015,yr+1)]
    for kind,b in periods:
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        ask=(days>=start)&(days<=end)
        if kind=='past':
            cut=start
            use=days<cut
            for t in (np.flatnonzero(ask)[0],np.flatnonzero(ask)[-1]):
                prior=axis<days[t]
                a=queue711.quantized(panel[panel.date<pd.Timestamp(days[t])],axis[prior],names)
                for small,big in zip(g.measure(a,np.array([len(a)])),(h,x,slots)):
                    np.testing.assert_array_equal(small[0],big[t])
        else:
            cut=end+1
            use=ask
        past=axis<cut
        v,_=prev.calendar(panel.loc[panel.date<pd.Timestamp(cut),['date','ticker']],names,days[use],cut,False)
        for j,horizon in enumerate(prev.H):
            vt=v[:,:,j]
            y=np.stack([queue711.labels(raw[past],axis[past],h[use,:,l],vt) for l in (0,1)],axis=2)
            for k,letter in enumerate(g.CHANNELS,1):
                key=dict(branch=tag,block=str(b),h=horizon,channel=letter)
                w=np.concatenate((x[use,:,:,k],y[:,:,:,k]),axis=2)
                for i,name in enumerate(names):
                    mask=~np.isnat(vt[:,i])
                    rows.append(dict(**key,kind=kind,ticker=name,**g.moments(w[mask,i])))
                if kind=='past':
                    support.extend(g.support(key,names,vt,w,x[ask,:,:,k]))
    return annual,rows,support



def run(check):
    guard(714,check,714)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue714.py'],check=True)
    screen712.preflight()
    records,stats,ready=[],[],[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        a,b,c=branch(tag,yr,source(f'{yr}-12-31'))
        records.extend(a)
        stats.extend(b)
        ready.extend(c)
    annual,rows,support=map(pd.DataFrame,(records,stats,ready))
    gate=pd.DataFrame([dict(channel=k,**r) for k in g.CHANNELS
                       for r in queue704.decisions(support[support.channel==k])])
    if list(map(len,(annual,rows,support,gate)))!=[102,3672,2754,18]:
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
