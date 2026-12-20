"""Profile of archived physical models, separately from their fitted corrections."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from . import issue
from .input import OLD
from ..waves_884.experiment import compare, io, require, schedule

NAMES='L_J XP C_J R F835 V837 N838 S839 S840 S841'.split()
ROOT=Path(__file__).resolve().parent
LO=np.array([0.,-1.])
HI=np.ones(2)


def design(x,j,d,u):
    a=np.stack([x[name] for name in NAMES])
    def relative(v):
        return np.log(v/a)+np.log(np.mean(a/v,axis=-1,keepdims=True))
    p,q=relative(j),relative(d)
    zero=np.zeros_like(p)
    correct=np.broadcast_to(np.log(u/j),a.shape)
    b=np.stack([x['XP']]+[x['L_J']]*9)
    return np.tile(a,(5,1,1)),np.concatenate([p,q,p,p,p]),np.concatenate([zero,zero,q,correct,np.log(b/a)])


def minimize(z,t,r):
    # Solve a constrained quadratic model at every step. Test all four edges
    # (including corners) if the unconstrained optimum lies outside the box.
    c=np.zeros(2)
    for it in range(80):
        w=z*c[0]+t*c[1]
        s=r*np.exp(-w)
        grad=np.array([np.sum(z*(1-s)),np.sum(t*(1-s))])/17+c
        if abs(c-np.clip(c-grad,LO,HI)).max()<1e-12:
            return c
        u=1+np.sum(s*z*z)/17
        v=1+np.sum(s*t*t)/17
        off=np.sum(s*z*t)/17
        rhs=np.array([u*c[0]+off*c[1],v*c[1]+off*c[0]])-grad
        e,f=rhs
        a,b=(e*v-f*off)/(u*v-off**2),(f*u-e*off)/(u*v-off**2)
        if 0<=a<=1 and -1<=b<=1:
            target=np.array([a,b])
        else:
            edges=[(a,min(1,max(-1,(f-off*a)/v))) for a in [0.,1.]]
            edges.extend((min(1,max(0,(e-off*b)/u)),b) for b in [-1.,1.])
            def value(pair):
                a,b=pair
                return .5*(u*a*a+v*b*b)+off*a*b-e*a-f*b
            target=np.array(min(edges,key=value))
        step=target-c
        # Compare actual and predicted decrease with expm1 near the optimum.
        shift=z*step[0]+t*step[1]
        direct=np.sum(step*grad)
        rate=1.
        for _ in range(44):
            change=np.sum(rate*shift+s*np.expm1(-rate*shift))/17+np.sum(rate*step*(c+.5*rate*step))
            if change<=.001*direct*rate+1e-16:
                c=np.clip(c+rate*step,LO,HI)
                break
            rate*=.5
        else:
            raise RuntimeError('LINE_SEARCH')
    raise RuntimeError(('KKT',c,grad))


def combine(x,j,d,u,hist):
    c=np.zeros((50,2))
    if hist:
        table={name:np.vstack([h[0][name] for h in hist]) for name in NAMES}
        j0,d0,u0,y=[np.concatenate([h[i] for h in hist]) for i in range(1,5)]
        a,z,t=design(table,j0,d0,u0)
        keep=y>0
        r=y[keep]/a[:,keep]
        c=np.stack([minimize(*vals) for vals in zip(z[:,keep],t[:,keep],r)])
    a,z,t=design(x,j,d,u)
    return a*np.exp(z*c[:,0,None,None]+t*c[:,1,None,None]),c


def prefix(data,half,poison):
    def op(v,k):
        if not poison:
            return v[:half]
        w=v.copy()
        w[half:]*=1.25+.125*k
        return w
    x,*rest=data
    return ({n:op(x[n],i) for i,n in enumerate(NAMES)},*(op(v,i+11) for i,v in enumerate(rest)))


def release():
    from . import check_next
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
        with np.load(OLD/'native'/(key+'.npz'),allow_pickle=False) as data:
            d,j=data['forecasts']
        x={n:full[n] for n in NAMES}
        inputs=x,j,d,prog[6]
        other=x,j,d,alt[6]
        require(old[key]['forecasts']['1140']==io.values_hash(prog[6]),'CHANGE')
        a,c=combine(*inputs,hist)
        b,k=check_next.combine(*other,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,2) and
                np.all((c>=LO)&(c<=HI)) and not c[:20,1].any(),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for func,inp,prior,out,coef in [(combine,inputs,hist,a,c),(check_next.combine,other,second,b,k)]:
            m=len(y)//2
            for poison in (False,True):
                part,w=func(*prefix(inp,m,poison),prior)
                compare(part[:,:m],out[:,:m],'FUTURE')
                issue.compare_all(w,coef,1e-9)
        for array in (a,b,j,d):
            array.setflags(write=False)
        packets[key]=(full,y,v,a,b)
        training[key]=dict(parent=old[key]['forecasts']['1140'],j=io.values_hash(j),d=io.values_hash(d),
                           coef=c.tolist(),error=diff)
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1184+i):io.values_hash(z) for i,z in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((*inputs,y))
            second.append((*other,y))
        print('ANCHOR',key,flush=True)
    return packets,locks,training,entries
