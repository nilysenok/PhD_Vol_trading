"""K750. Historical incidence and forecast design only."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import pair591 as p,queue747 as r,cache621

DIR=ROOT/'early_747'


def prepare(tag,yr,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    history={h:r.History() for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        for h,a in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=data[tag,h,str(b)]
            B,X=base['B'],base['XP']
            assert B.shape==X.shape==(len(s),17) and np.all((B>0)&(X>0))
            x=(X-B)/(X+B)
            signals,wide,zero=r.state(x)
            a.report(start,names,key,signals,zero,out)
            if str(b)!=str(yr):
                y,v=p.labels(panel,s,names,h)
                both,same,t=r.mask(names,s,y,v,end)
                a.append(s,both,same,t,x,signals,wide,end)


def decisions(geom):
    for (branch,h,signal),a in geom.groupby(['branch','h','signal']):
        q=a.block.str.contains('Q')
        for field in ('weak','strong'):
            wins=a[q][field].sum()
            outer=a[~q][field].item()
            yield dict(branch=branch,h=h,signal=signal,mode=field,wins=wins,outer=outer,
                       passed=int(wins*4>=q.sum()*3 and outer))


def run(check):
    guard(747,check,747)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue747.py'],check=True)
    out={k:[] for k in ('pairs','names','geometry')}
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for k,n in [('pairs',136),('names',17),('geometry',3)]:
        a=result[k]
        assert len(a)==54*n
        first=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(first)==24*n
        pd.testing.assert_frame_equal(first.iloc[:12*n].reset_index(drop=True),
                                      first.iloc[12*n:].reset_index(drop=True),check_exact=True)
    result['decision']=pd.DataFrame(decisions(result['geometry']))
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        path=DIR/(k+'.csv')
        data=a.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(k,len(data),sha256(data).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
