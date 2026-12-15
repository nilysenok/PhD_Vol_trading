"""K774. Geometry on causal development prefixes. No scores."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen768 import sha
from . import queue746 as prev,cache621,queue771 as r,pair591 as p

DIR=ROOT/'early_771'


def branch(tag,yr,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    history={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        f=frame[frame.date<=pd.Timestamp(end)]
        z=r.query(f,s,names)
        code=sha(z)
        for t in (0,-1):
            short=f[f.date<pd.Timestamp(s[t])]
            assert np.array_equal(r.query(short,s[[t]],names),z[[t]])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            y,v=p.labels(f,s,names,h)
            assert bases[tag,h,str(b)]['XP'].shape==y.shape
            for i,name in enumerate(names):
                d=f[f.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            prev.support(old,start)
            if old:
                dates,targets,ticker,rows=map(np.concatenate,zip(*old))
                days=len(np.unique(dates[rows[:,0]==1]))
            else:
                days=0
            rank=dict(old=0,new=0)
            stable=0
            for j,name in enumerate(names):
                past=rows[ticker==j] if old else np.empty((0,25),dtype='<i8')
                for part,a in [('old',past),('new',z[y[:,j]>0,j])]:
                    fields,strong=r.moments(a)
                    rank[part]+=fields['rank']
                    if part=='old':
                        stable+=strong
                    out['moments'].append(dict(**key,ticker=name,part=part,**fields,sha256=code))
            active=days>=22 and min(rank.values())==17
            out['support'].append(dict(**key,days=days,**rank,stable=stable,active=int(active),
                                       strict=int(active and stable==17)))
            if str(b)!=str(yr):
                mask=prev.trainmask(names,y,v)
                pos,j=np.where(mask)
                old.append((s[pos],v[mask],j,z[mask]))
        print(tag,b,flush=True)


def gates(data):
    for (tag,h),df in data.groupby(['branch','h']):
        q=df.block.str.contains('Q')
        row=dict(branch=tag,h=h)
        for k,w in [('active',''),('strict','f')]:
            wins=df.loc[q,k].sum()
            outer=df.loc[~q,k].item()
            row.update({w+'wins':wins,w+'outer':outer,w+'passed':int(wins*4>=q.sum()*3 and outer)})
        yield row


def run(check):
    guard(771,check,771)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue771.py'],check=True)
    out=dict(moments=[],support=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        same=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[1836,54,6]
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
