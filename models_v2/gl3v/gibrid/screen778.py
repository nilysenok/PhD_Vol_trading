"""K781. Re-use of facts through both phases of a paired contrast."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen774 import sha
from . import screen777 as before,queue777 as clock,cache621,queue778 as r

DIR=ROOT/'early_778'


def inputs():
    items={'files':'60b224ea21e9df67ab9fd889a3c0e85b550f2ce940b093c9f9ad3f9d9d47932b',
           'clock':'51adabc7d62dfc302295c226ec5ac2e294d8c1f464c654e652ce723c3e00a6a2',
           'support':'f76b6288e3fef63a0510af05da7fa41feb841e3c5e072cfc36b4d37cdb9f37d1',
           'gate':'d9ae7c39446eb98003f0247adc547475aab3d9b995de21be8eb780bfabd430e9'}
    for k,d in items.items():
        assert sha256((before.DIR/(k+'.csv')).read_bytes()).hexdigest()==d
    gate=pd.read_csv(before.DIR/'gate.csv')
    assert len(gate)==18 and gate.passed.sum()==15 and gate[gate.passed==0].h.eq(22).all()
    return pd.read_csv(before.DIR/'files.csv').set_index('branch'),pd.read_csv(before.DIR/'support.csv')


def digest(w,t):
    return sha256(w.astype('<i8').tobytes()+t.astype('<i8').tobytes()).hexdigest()


def read(tag,yr,ref):
    files,old=ref
    panel,names,dates,rv,issue=before.inputs(tag,yr)
    clocks,rows=clock.build(dates,names,rv,issue,range(len(dates)))
    assert sha(rows)==files.loc[tag,'receipts']
    assert sha256(issue.astype('<f8').tobytes()).hexdigest()==files.loc[tag,'issued']
    for b in blocks(yr):
        at=(dates>=np.datetime64(b.start_time,'D'))&(dates<=np.datetime64(b.end_time,'D'))
        x=old[(old.branch==tag)&(old.block==str(b))]
        assert len(x)==9 and x.sha256.eq(sha(clocks[at])).all()
    return panel,names,dates,rv,issue,rows


def branch(tag,yr,out,ref):
    panel,names,dates,rv,issue,rows=read(tag,yr,ref)
    z=r.measures(rows)
    out['files'].append(dict(branch=tag,days=len(rows),sha256=sha(z)))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        at=np.flatnonzero((dates>=start)&(dates<=end))
        w=r.windows(rv,rows,at)
        t=r.summary(w,z)
        for pos in (0,-1):
            cut=at[pos]
            short=np.stack([clock.receipts(dates[:cut],name,rv[:cut,i],issue[:cut,i])[2]
                            for i,name in enumerate(names)],axis=1)
            assert np.array_equal(short,rows[:cut])
            u=r.windows(rv[:cut],short,[cut])
            v=r.summary(u,r.measures(short))
            np.testing.assert_array_equal(w[[pos]],u)
            np.testing.assert_array_equal(t[[pos]],v)
        key=dict(branch=tag,block=str(b))
        out['blocks'].append(dict(**key,**r.block(w),sha256=digest(w,t)))
        out['profiles'].extend(dict(**key,**item) for item in r.profile(w,t,names))
        print(tag,b,flush=True)
    return z[dates<np.datetime64('2016-01-01')]


def gates(a):
    for (tag,k),g in a[~a.block.str.contains('Q')].groupby(['branch','signal']):
        m=((g.stablepos+g.stableneg)*2>g.active).sum()
        assert len(g)==17
        yield dict(branch=tag,signal=k,names=m,passed=int(m==17))


def run(check):
    guard(777,check,778)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue778.py'],check=True)
    ref=inputs()
    out=dict(files=[],blocks=[],profiles=[])
    prior=None
    for tag,yr in cache621.ENDS.items():
        data=branch(tag,yr,out,ref)
        if prior is not None:
            np.testing.assert_array_equal(prior,data)
        prior=data
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['profiles']))
    assert [len(x) for x in result.values()]==[2,18,1836,12]
    for k in ('blocks','profiles'):
        same=result[k].loc[lambda a:a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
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
