"""K669. The dates of observed labels affect availability counts only."""
import subprocess
import sys
import pandas as pd
import numpy as np
from . import queue666 as g, queue664 as episode, pair591 as p
from .screen591 import ROOT,guard,source

DIR=ROOT/'early_666'


def at(frame,names,dates):
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    j=axis.searchsorted(dates)-1
    if (j<0).any() or (axis[j]>=dates).any():
        raise ValueError('missing prefix')
    return episode.indicators(frame,axis,names)[j]


def mature(frame,names,days,h):
    y,v=p.labels(frame,days,names,h)
    return (y>0)&~np.isnat(v)&~((np.array(names)=='IRAO')&(v==episode.BREAK))


def scan(frame,yr,tag):
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    observed=[]
    hist={h:[] for h in (1,5,22)}
    limits=[]
    for q in pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'):
        begin,end=np.datetime64(q.start_time,'D'),np.datetime64(q.end_time,'D')
        days=axis[(axis>=begin)&(axis<=end)]
        local=frame.loc[frame.date<=q.end_time].copy()
        x=at(local,names,days)
        v,b=g.votes(x)
        np.testing.assert_array_equal(v['C'],(episode.breadth(x)>=0)&(x>=0))
        for t in (0,-1):
            clip=frame.loc[frame.date<days[t]].copy()
            changed=frame.copy()
            changed.loc[changed.date>=days[t],'rv']=0.
            for f in (clip,changed):
                z=at(f,names,days[[t]])
                np.testing.assert_array_equal(z,x[[t]])
                for a,c in zip((v,b),g.votes(z)):
                    for k in a:
                        np.testing.assert_array_equal(a[k][[t]],c[k])
        key=dict(branch=tag,block=str(q))
        limits.append(dict(**key,days=len(days),**{k:a.sum() for k,a in b.items()}))
        for h,history in hist.items():
            ok=mature(local,names,days,h)
            piece={k:a*ok for k,a in v.items()}
            history.append(piece)
            together={k:np.concatenate([item[k] for item in history]) for k in v}
            for scope,values in [('Q',piece),('YTD',together)]:
                observed.extend(dict(**key,h=h,scope=scope,**r) for r in g.coverage(values,names))
    return observed,limits


def run(check):
    guard(666,check,666)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue666.py'],check=True)
    syn,cal=g.synthetic()
    results=dict(synthetic=syn,calibration=cal,coverage=[],bounds=[])
    for yr,tag in ((2016,'full'),(2018,'T2019')):
        frame=source(f'{yr}-12-31')
        cov,lim=scan(frame.loc[frame.date.dt.year<yr],yr,tag)
        results['coverage'].extend(cov)
        results['bounds'].extend(lim)
    DIR.mkdir(exist_ok=True)
    for k,rows in results.items():
        dest=DIR/(k+'.csv')
        data=pd.DataFrame(rows).to_csv(index=False).encode()
        if check:
            if dest.read_bytes()!=data:
                raise ValueError(k)
        else:
            with dest.open('xb') as f:
                f.write(data)
    print(pd.DataFrame(syn).to_string(index=False))
    print(pd.DataFrame(results['coverage']).query(
        "ticker=='ALL' and scope=='Q' and block=='2015Q1' and branch=='full'").to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv)
