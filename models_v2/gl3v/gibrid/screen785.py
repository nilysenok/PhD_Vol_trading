"""K788. Early diagnostics. No target access or new forecast loss."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen777 import inputs
from . import cache621,queue728 as step,queue785 as r

DIR=ROOT/'early_785'


def replay(frame,names,cut,dates,params):
    raw=step.replay(frame,names,cut,dates,params)
    for i in [0,len(dates)-1]:
        subset=frame[frame.date<pd.Timestamp(dates[i])]
        short=step.replay(subset,names,cut,dates[[i]],params)
        for k,x in enumerate(raw):
            expected=x[:,[i]] if k==0 else x if k<=2 else x[[i]]
            np.testing.assert_array_equal(short[k],expected)
    return raw


def branch(tag,yr,params,out):
    frame,names,dates,rv,issue=inputs(tag,yr)
    xp=np.log(issue[:,:,1:])
    last=None
    seen=0
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        ix=np.flatnonzero((dates>=start)&(dates<=end))
        sub=frame[frame.date<=pd.Timestamp(end)]
        par=params[(params.branch==tag)&(params.block==str(b))]
        raw=replay(sub,names,start,dates[ix],par)
        states,v,ready,stamp,y,*pre=raw
        q=par.qP.to_numpy()
        r.verify(r.curve(states,v)[:,ready],xp[ix][:,ready])
        for kind in ['I','G']:
            boundary=kind=='G'
            group=ix[((ix==ix[0])&(ix>0))==boundary]
            if boundary and last is not None:
                oldstate,qa,va,active=last
            else:
                oldstate,qa,va,active=states,q,v,ready
            k=r.select(group,dates,rv,names,ready,active)
            j=k-ix[0]
            prev=oldstate[:,:len(k)] if boundary else oldstate[:,j-1]
            obs=rv[k-1]
            np.testing.assert_array_equal(stamp[j],np.broadcast_to(dates[k-1,None],obs.shape))
            np.testing.assert_array_equal(y[j],obs)
            a=r.prior(prev,qa,va)
            z=r.measure(xp[k-1],xp[k],a,va,np.stack(pre)[:,j],v,obs,boundary)
            assert all(np.isfinite(x).all() for x in z.values())
            key=dict(branch=tag,block=str(b),kind=kind)
            out['support'].append(dict(**key,all=len(group),n=len(k),priorG=seen,active=int((seen if boundary else len(k))>=22)))
            for hidx,h in enumerate(r.H):
                for i,name in enumerate(names):
                    row={field:values[i,hidx] for field,values in z.items()}
                    out['detail'].append(dict(**key,h=h,ticker=name,all=len(group),n=len(k),**row))
            if boundary:
                seen+=len(k)
        last=(states[:,[-1]],q,v,ready)
        print(tag,b,flush=True)


def aggregate(table):
    for (tag,h,kind),a in table.groupby(['branch','h','kind']):
        for what,g in [('total',a),('outer',a[~a.block.str.contains('Q')])]:
            n=int(g.n.sum())
            row=dict(branch=tag,h=h,kind=kind,scope=what,all=int(g['all'].sum()),n=n)
            row.update({name:int(g[name].sum()) for name in r.COUNTS})
            row.update({name:np.sqrt(g[name].sum()/max(1,n)) for name in r.FIELDS})
            yield dict(**row,RN=g.RN.sum())


def gates(a):
    for (tag,kind),x in a.groupby(['branch','kind']):
        quarter=x.block.str.contains('Q')
        n=x.loc[quarter,'active'].sum()
        o=x.loc[~quarter,'active'].item()
        for h in r.H:
            yield dict(branch=tag,h=h,kind=kind,wins=n,outer=o,passed=int(n*4>=quarter.sum()*3 and o))


def run(check):
    guard(783,check,785)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue785.py'],check=True)
    path=ROOT/'early_592'/'params.csv'
    assert sha256(path.read_bytes()).hexdigest()=='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a'
    params=pd.read_csv(path,float_precision='round_trip',dtype={'block':str})
    out=dict(support=[],detail=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,params,out)
    tables={k:pd.DataFrame(rows) for k,rows in out.items()}
    for a in tables.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    tables['summary']=pd.DataFrame(aggregate(tables['detail']))
    tables['gate']=pd.DataFrame(gates(tables['support']))
    assert [len(a) for a in tables.values()]==[36,1836,24,12]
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
