"""K793. Closed early blocks and exact diagnostic pair sums."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue790 as r,pair591 as p

DIR=ROOT/'early_790'


def branch(tag,yr,out):
    frame,inputs=read(f'{yr}-12-31')
    z,source=r.measurements(frame,inputs)
    ref=ROOT/'early_789/files.csv'
    assert sha256(ref.read_bytes()).hexdigest()=='61bbe59acaab75b59db78834518abd0d4fd29424ca5bc430d3cfdb3e2d2730a5'
    assert sha(z)==pd.read_csv(ref).set_index('branch').loc[tag,'sha256']
    names=sorted(source)
    base,_=cache621.load(tag)
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        np.testing.assert_array_equal(base[tag,1,str(b)]['B'],p.query(panel,s,names)['B'])
        for h in (1,5,22):
            y,t=p.labels(panel,s,names,h)
            xp=base[tag,h,str(b)]['XP']
            assert xp.shape==y.shape and np.isfinite(xp).all() and (xp>0).all()
            records={}
            for i,name in enumerate(names):
                d,items=source[name]
                rows=[]
                ix=d.searchsorted(s)
                count=0
                for a,(day,j) in enumerate(zip(s,ix)):
                    f=xp[a,i]
                    u=r.feature(d,items,day,f)
                    if a in (0,len(s)-1):
                        assert u==r.feature(d[:j],items[:j],day,f)
                    if j>=len(d) or d[j]!=day:
                        assert np.isnat(t[a,i])
                        continue
                    count+=1
                    if j+h>=len(d) or d[j+h]>end:
                        assert np.isnat(t[a,i])
                        continue
                    tp=t[a,i]
                    assert day<tp==d[j+h] and tp<=end
                    if u is None or not y[a,i]>0 or (name=='IRAO' and tp==r.previous.BROKEN):
                        continue
                    rows.append(r.target(u,y[a,i],f,tp))
                records[name]=(count,rows)
            r.summary(dict(branch=tag,block=str(b),h=h),records,out)


def run(check):
    guard(790,check,789)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue789.py',
                    'tests/gl3v_gibrid/test_queue790.py'],check=True)
    out=dict(detail=[],summary=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out)
    tables={k:pd.DataFrame(v,dtype=object) for k,v in out.items()}
    for a in tables.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    tables['gate']=pd.DataFrame(r.gates(tables['summary']))
    assert [len(x) for x in tables.values()]==[4590,270,30]
    DIR.mkdir(exist_ok=True)
    for key,t in tables.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(t),sha256(data).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
