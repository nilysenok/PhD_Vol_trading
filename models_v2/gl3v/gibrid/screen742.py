"""K745. No evaluated periods. Summary only."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue742 as g,cache621

DIR=ROOT/'early_742'


def prepare(tag,yr,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in [pd.Period('2014',freq='Y')]+blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        key=dict(branch=tag,block=str(b))
        raw=[]
        for name in names:
            sub=panel[panel.ticker==name]
            a=g.observe(sub,s,name=='IRAO')
            for j in [0,len(s)-1]:
                prefix=sub[sub.date<pd.Timestamp(s[j])]
                short=g.observe(prefix,s[[j]],name=='IRAO')
                assert np.array_equal(a[[j]],short)
            raw.append(a)
        raw=np.stack(raw,axis=1)
        out['masks'].append(dict(**key,sha256=sha256(raw.astype('<i8').tobytes()).hexdigest()))
        for h in (1,5,22):
            masks,packet=g.paths(panel,names,s,h,raw)
            for i,name in enumerate(names):
                out['coverage'].append(dict(**key,h=h,ticker=name,requests=len(s),
                                       **{k:m[:,i].sum() for k,m in masks.items()}))
            out['moments'].extend(dict(**key,h=h,**row) for row in
                                   g.moments(names,s,packet,h,str(b)==str(yr)))


def decide(m):
    a=m[(m.axis=='all')&(m.block!='2014')]
    for (branch,h,signal),z in a.groupby(['branch','h','signal']):
        b=z.pivot(index='block',columns='base',values='flag')
        assert b.shape[1]==2 and not b.isna().any().any()
        q=b.index.str.contains('Q')
        wins=int(b[q].all(axis=1).sum())
        outer=int(b[~q].all(axis=1).item())
        yield dict(branch=branch,h=h,signal=signal,wins=wins,outer=outer,
                   passed=int(outer and wins*4>=q.sum()*3))


def run(check):
    guard(741,check,742)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue742.py'],check=True)
    out={k:[] for k in ('masks','coverage','moments')}
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        common=a[a.block.str.startswith(('2014','2015Q'))].drop(columns='branch')
        assert len(common.drop_duplicates())*2==len(common)
    result['decision']=pd.DataFrame(decide(result['moments']))
    assert len(result['moments'])==18*(20+2*29)
    assert len(result['decision'])==18
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
