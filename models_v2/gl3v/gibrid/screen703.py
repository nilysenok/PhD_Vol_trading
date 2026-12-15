"""K706. Two independent archival horizons of early development only."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue687 as prev, queue703 as g, cache621
from .screen591 import ROOT,guard,source
from .screen686 import blocks

DIR=ROOT/'early_703'


def outputs():
    return {k:[] for k in ('coverage','counts','contrasts','triples','annual')}


def branch(tag,yr,panel,data,out,release):
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    if len(names)!=17:
        raise ValueError('roster')
    for year in range(2015,yr+1):
        key=dict(branch=tag,year=year)
        prefix=panel[panel.date.dt.year<=year].copy()
        state=g.data(prefix,names)
        days=axis[axis.astype('datetime64[Y]')==np.datetime64(str(year))]
        cut=np.datetime64(str(year+1)+'-01-01')
        parts={h:{} for h in g.H}
        periods=[str(b) for b in blocks(yr) if b.start_time.year==year]
        xp=np.concatenate([np.stack([data[tag,h,b]['XP'] for h in g.H],2) for b in periods])
        prepared=[g.query(state,names,name,days,xp[:,i]) for i,name in enumerate(names)]
        v,y=prev.calendar(prefix,names,days,cut,release)
        for i,name in enumerate(names):
            q,codes,bands=prepared[i]
            triple=g.check_triples(days,v[:,i],q,codes,y[:,i] if release else None)
            if release:
                out['triples'].append(dict(**key,ticker=name,**triple))
            for j,h in enumerate(g.H):
                ok=~np.isnat(v[:,i,j])
                stats=g.coverage(codes[:,j],bands[:,j],ok)
                out['coverage'].append(dict(**key,h=h,ticker=name,**stats))
                if not release:
                    continue
                take=ok&(codes[:,j,0]==1)
                Y=y[take,i,j]
                Q=q[take,j]
                parts[h][name]=np.rec.fromarrays([v[take,i,j],Y/Q,Y>4.*Q,*codes[take,j,1:].T],
                                                names=['date','R','event',*g.CODES[1:]])
        if release:
            for h in g.H:
                g.derive(dict(**key,h=h),parts[h],out)


def run(check,release):
    guard(702,check,703)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue703.py'],check=True)
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,source(f'{yr}-12-31'),data,out,release)
    DIR.mkdir(exist_ok=True)
    for (k,v),n in zip(out.items(),(306,7344,324,102,18)):
        if not release and k!='coverage':
            assert not v
            continue
        if len(v)!=n:
            raise ValueError(k)
        a=pd.DataFrame(v)
        packet=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check or release and k=='coverage':
            np.testing.assert_equal(path.read_bytes(),packet)
        else:
            with path.open('xb') as f:
                f.write(packet)
        print(k,n)
        if k=='annual':
            print(a.to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
