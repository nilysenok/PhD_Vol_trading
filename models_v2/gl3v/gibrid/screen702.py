"""K705. Early development, frozen directions before derivatives."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue687 as prev, queue702 as g, cache621
from .screen591 import ROOT,guard,source
from .screen686 import blocks

DIR=ROOT/'early_702'


def outputs():
    return {k:[] for k in ('coverage','networks','directions','support','score','comparison','decision')}


def branch(tag,yr,panel,data,out,release):
    results=[]
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    current=[]
    for b in blocks(yr):
        key=dict(branch=tag,block=str(b))
        cut,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days=axis[(axis>=cut)&(axis<=end)]
        s=axis[(axis>=np.datetime64('2015-01-01'))&(axis<cut)]
        prefix=panel.loc[panel.date<pd.Timestamp(cut)].copy()
        v,r=prev.calendar(prefix,names,s,cut,True)
        use=~np.isnat(v).any((1,2))
        if len(s) and use.sum()<22:
            raise ValueError('support')
        xp,t=(np.concatenate([a[k] for a in current]) if current else np.empty((0,17,3)) for k in (0,1))
        w=prev.features(xp,t)
        vt,y=prev.calendar(panel,names,days,end+1,release)
        take=~np.isnat(vt).any((1,2))
        if take.sum()<2 or (vt[take]!=vt[take,:1]).any() or (vt[take]<cut).any():
            raise ValueError('comparison dates')
        out['coverage'].append(dict(**key,train=use.sum(),n=take.sum(),
                                    last=str(days[take][-1]),vmax=str(vt[take].max())))
        new=tuple(np.stack([data[tag,h,str(b)][name] for h in prev.H],axis=2) for name in ('XP','T'))
        if str(b)!=str(yr):
            current.append(new)
        if not len(s):
            continue
        z=w[use,:,:,2]
        center=z.mean(0)
        network=g.graph(key,names,out)
        for j,h in enumerate(prev.H):
            grad,H=g.moments(r[use,:,j]/xp[use,:,j],z[:,:,j],s[use])['S']
            maps,norms,coef=g.solve(grad,H,network)
            g.check(key,h,names,center[:,j],coef,grad,H)
            for channel,arr,norm in zip(g.CHANNELS,maps,norms):
                ix=dict(**key,h=h,channel=channel)
                info=g.support(z[:,:,j]-center[:,j],arr)
                out['support'].append(dict(**ix,**info))
                for k,vec in enumerate(arr):
                    for name,u in zip(names,vec):
                        out['directions'].append(dict(**ix,k=k,ticker=name,u=u))
                if not release:
                    continue
                x=prev.features(*new)[take,:,j,2]-center[:,j]
                W,curv,stats=g.measure(x,y[take,:,j]/new[0][take,:,j],arr)
                for k,a in enumerate(norm):
                    out['score'].append(dict(**ix,k=k,W=W[k],H=curv[k],norm=a))
                rec=dict(**ix,**stats)
                out['comparison'].append(rec)
                results.append(rec)
    if release:
        for h in prev.H:
            for channel in g.CHANNELS:
                rows=[x for x in results if x['h']==h and x['channel']==channel]
                if len(rows)!=(yr-2015)*4 or rows[-1]['block']!=str(yr):
                    raise ValueError('blocks')
                wins=sum(a['good'] for a in rows[:-1])
                outer=rows[-1]['good']
                out['decision'].append(dict(branch=tag,h=h,channel=channel,wins=wins,outer=outer,
                                       passed=outer and wins*4>=len(rows)*3))


def run(check,release):
    guard(702,check,702)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue702.py'],check=True)
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,source(f'{yr}-12-31'),data,out,release)
    DIR.mkdir(exist_ok=True)
    for (k,v),n in zip(out.items(),(18,2176,41616,144,2448,144,18)):
        if not release and k in ('score','comparison','decision'):
            assert not v
            continue
        if len(v)!=n:
            raise ValueError(k)
        a=pd.DataFrame(v)
        packet=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check or release and k in ('coverage','networks','directions','support'):
            np.testing.assert_equal(path.read_bytes(),packet)
        else:
            with path.open('xb') as f:
                f.write(packet)
        print(k,n)
        if k=='decision':
            print(a.to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
