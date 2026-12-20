"""Decompose the signed effect of direct estimation. No final data interfaces."""
from collections import defaultdict
import json
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule
from . import issue
from .next import ROOT, NAMES, minimize, prefix, LO, HI


def components(x,j,u,v):
    a=np.stack([x[name] for name in NAMES])
    z=np.log(j/a)+np.log((a/j).mean(2,keepdims=True))
    t=np.log(u/j)
    m=np.mean(t,axis=1,keepdims=True)
    none=np.zeros_like(z)
    def expand(*items):
        return np.concatenate([np.broadcast_to(item,a.shape) for item in items])
    return (np.tile(a,(5,1,1)),expand(0,0,0,0,-t),
            expand(none,z,z,z,z),expand(t,m,t-m,np.log(v/j),none))


def combine(x,j,u,v,hist):
    c=np.zeros((50,2))
    if hist:
        table={name:np.vstack([h[0][name] for h in hist]) for name in NAMES}
        j0,u0,v0,y=[np.concatenate([h[i] for h in hist]) for i in range(1,5)]
        a,o,z,t=components(table,j0,u0,v0)
        keep=y>0
        ratio=y[keep]*np.exp(-o[:,keep])/a[:,keep]
        c=np.stack([minimize(*vals) for vals in zip(z[:,keep],t[:,keep],ratio)])
    a,o,z,t=components(x,j,u,v)
    return a*np.exp(o+z*c[:,0,None,None]+t*c[:,1,None,None]),c


def release():
    from . import check_third
    packets,old,details,entries=issue.release()
    for name,value in [('TRAIN',details),('LOCK',old)]:
        require(value==json.loads((ROOT/'results1'/f'{name}.json').read_text()),'PARENT_'+name)
    states,backup=defaultdict(list),defaultdict(list)
    locks={}
    training={}
    for key,(full,y,v,prog,alt) in packets.items():
        meta=schedule()[key]
        axis=meta['tag'],meta['h']
        hist,second=states[axis],backup[axis]
        require(len(hist)==len(second)==old[key]['history'],'PRIOR')
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as data:
            j=data['forecasts'][1]
        x={n:full[n] for n in NAMES}
        inputs=x,j,prog[6],prog[5]
        other=x,j,alt[6],alt[5]
        sha=[io.values_hash(prog[i]) for i in (6,5)]
        require(sha==[old[key]['forecasts'][str(i)] for i in (1140,1139)],'CHANGE')
        a,c=combine(*inputs,hist)
        b,k=check_third.combine(*other,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,2) and
                np.all((c>=LO)&(c<=HI)) and not c[:10,0].any() and not c[40:,1].any(),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for func,inp,prior,out,coef in [(combine,inputs,hist,a,c),(check_third.combine,other,second,b,k)]:
            m=len(y)//2
            for poison in (False,True):
                part,w=func(*prefix(inp,m,poison),prior)
                compare(part[:,:m],out[:,:m],'FUTURE')
                issue.compare_all(w,coef,1e-9)
        a.setflags(write=False)
        b.setflags(write=False)
        packets[key]=(full,y,v,a,b)
        # Ex ante decomposition uses all 17 names before any mask.
        step=np.log(prog[6]/j)
        mean=step.mean(axis=1,keepdims=True)
        sse=float(np.mean(step**2))
        common=float(np.mean(mean**2))
        resid=float(np.mean((step-mean)**2))
        require(abs(sse-common-resid)<1e-13,'DECOMP')
        training[key]=dict(parent=sha,j=io.values_hash(j),coef=c.tolist(),error=diff,
                           total=sse,common=common,resid=resid,avg=float(mean.mean()))
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1234+i):io.values_hash(z) for i,z in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((*inputs,y))
            second.append((*other,y))
        print('REVERSE',key,flush=True)
    return packets,locks,training,entries
