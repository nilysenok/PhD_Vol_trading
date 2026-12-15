"""K759. Development paths only. Gate checked before any numerical moment."""
from decimal import getcontext
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue756 as r,cache621

DIR=ROOT/'early_756'


def prepare(tag,yr,out,release):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in [pd.Period('2014',freq='Y')]+blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        key=dict(branch=tag,block=str(b))
        raw=[(*r.daily(panel[panel.ticker==i]),i=='IRAO') for i in names]
        a=r.current(raw,s)
        for t in (0,len(s)-1):
            short=[(d[d<=s[t]],y[d<=s[t]],bad) for d,y,bad in raw]
            assert np.array_equal(a[[t]],r.current(short,s[[t]]))
        y,status=r.settle(raw,s,a)
        out['support'].extend(dict(**key,**row) for row in r.support(a,y,status))
        if release:
            out['moments'].extend(dict(**key,**row) for row in r.moments(a,y,s,names,str(b)==str(yr)))


def decide(a,m=None):
    for (branch,signal),b in a[a.block!='2014'].groupby(['branch','signal']):
        w=b.set_index('block').ready.astype(bool)
        q=w.index.str.contains('Q')
        meta=dict(branch=branch,signal=signal)
        if m is not None:
            v=m[(m.branch==branch)&(m.signal==signal)&(m.block!='2014')]
            w &= v[(v.axis=='all')&(v.key=='raw')].set_index('block').stable.astype(bool)
            meta['names']=v[v.axis=='ticker'].positive.sum()
        wins=int(w[q].sum())
        outer=int(w[~q].item())
        yield dict(**meta,wins=wins,outer=outer,passed=int(wins*4>=q.sum()*3 and outer and meta.get('names',17)>=9))


def ready(a):
    for _,b in a[a.block!='2014'].groupby('branch'):
        w=b.groupby('block').ready.min()
        q=w.index.str.contains('Q')
        assert w[~q].item() and w[q].sum()*4>=q.sum()*3


def run(check,release):
    guard(756,check,756)
    getcontext().prec=55
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue756.py'],check=True)
    if release:
        run(True,False)
        ready(pd.read_csv(DIR/'support.csv'))
    out=dict(support=[],moments=[])
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    for a in result.values():
        common=a[a.block.str.startswith(('2014','2015Q'))].drop(columns='branch')
        assert len(common.drop_duplicates())*2==len(common)
    a=result['support']
    assert len(a)==60
    result['gate']=pd.DataFrame(decide(a))
    if release:
        result['decision']=pd.DataFrame(decide(a,result['moments']))
        assert len(result['moments'])==294
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check or release and k in ('support','gate'):
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
