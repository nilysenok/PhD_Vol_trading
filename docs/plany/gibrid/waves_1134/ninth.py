"""Profiled QLIKE with seventeen personal level terms and a projected 2D Newton step."""
from collections import defaultdict
import numpy as np
from ..waves_884.experiment import compare, io, require, schedule, score
from . import issue,third,fifth
from .seventh import read
from .target_dispersion import signals
from .next import LO,HI


def solve(z,u,r):
    n=(r>0).sum(axis=0)+22.
    def step(c):
        w=z*c[0]+u*c[1]
        s=r*np.exp(-w)
        d=np.log((22.+s.sum(axis=0))/n)
        v=s*np.exp(-d)
        error=(r>0)-v
        grad=c+np.array([np.sum(error*f) for f in (z,u)])/17
        x=(v*z).sum(0)
        y=(v*u).sum(0)
        aa=1.+(np.sum(v*z*z)-np.sum(x*x/n))/17
        ab=(np.sum(v*z*u)-np.sum(x*y/n))/17
        bb=1.+(np.sum(v*u*u)-np.sum(y*y/n))/17
        return d,v,grad,aa,ab,bb
    c=np.zeros(2)
    for it in range(80):
        d,v,g,a,o,b=step(c)
        if abs(c-np.clip(c-g,LO,HI)).max()<1e-12:
            require(abs((r>0).sum(0)-v.sum(0)+22*(1-np.exp(-d))).max()<1e-8,'KKT_D')
            return np.r_[c,d]
        e,f=np.array([a*c[0]+o*c[1],b*c[1]+o*c[0]])-g
        det=a*b-o**2
        require(det>0,'HESSIAN')
        target=np.array([(e*b-o*f)/det,(f*a-o*e)/det])
        if (target<LO).any() or (target>HI).any():
            edges=[(p,min(1,max(-1,(f-o*p)/b))) for p in (0.,1.)]
            edges+=[(min(1,max(0,(e-o*q)/a)),q) for q in (-1.,1.)]
            def energy(pair):
                p,q=pair
                return .5*(a*p*p+b*q*q)+o*p*q-e*p-f*q
            target=np.array(min(edges,key=energy))
        diff=target-c
        direct=np.sum(diff*g)
        scale=1.
        for j in range(42):
            # Keeping d fixed here would reject valid steps in the profiled problem.
            new=np.clip(c+scale*diff,LO,HI)
            p,q=new-c
            h=z*p+u*q
            dd=np.log1p(np.sum(v*np.expm1(-h),axis=0)/n)
            change=(np.sum((r>0)*h)+np.sum(n*dd))/17+np.sum((new-c)*(new+c))*.5
            if change<=.001*direct*scale+1e-14:
                c=new
                break
            scale*=.5
        else:
            raise ArithmeticError('STEP')
    raise ArithmeticError(('KKT',c,g))


def combine(K,V,U,hist):
    c=np.zeros((50,19))
    if hist:
        base=np.concatenate([t[0] for t in hist])
        z=np.log(np.concatenate([t[1] for t in hist],axis=1)/base)
        u=np.concatenate([t[2] for t in hist],axis=1)
        y=np.concatenate([t[3] for t in hist])
        ratio=np.where(y>0,y/base,0.)
        c=np.stack([solve(z[j%25],t,ratio) for j,t in enumerate(u)])
    Z=np.tile(np.log(V/K),(2,1,1))
    return K*np.exp(c[:,0,None,None]*Z+c[:,1,None,None]*U+c[:,None,2:]),c


def release():
    from . import check_ninth
    packets,old,details,entries=third.release()
    require(details==read(3,'TRAIN') and old==read(3,'LOCK'),'PARENT')
    nested=read(7,'TRAIN')
    fixed=read(7,'LOCK')
    history=defaultdict(list)
    backup=defaultdict(list)
    locks={}
    training={}
    def controls(key):
        bank=dict(packets[key][0])
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as data:
            bank.update(dict(zip(data['rules'],data['forecasts'])))
        return np.stack([bank[name] for name in score.CONTROLS])
    fifth.alignment(entries)
    variables={}
    for title in sorted({k.rsplit('_',1)[0] for k in packets}):
        trio=[f'{title}_{h}' for h in (1,5,22)]
        _,keys,s,_,_,_=entries[trio[0]]
        require(all(np.array_equal(s,entries[k][2]) for k in trio),'GRID')
        live,n=fifth.support(keys,s.astype(int))
        A,D=controls(trio[0]),controls(trio[1])
        U,valid=signals(A,D,live)
        p=fifth.positions(live,4)
        require(n[0]==valid.sum() and np.array_equal(valid,p>=0),'CLOCK')
        now=np.log(A)
        past=np.log(np.take_along_axis(D,np.maximum(0,p)[None],axis=1))
        second_form=np.zeros_like(U)
        for j in range(25):
            before=np.delete(past,j,axis=0)
            after=np.delete(now,j,axis=0)
            second_form[j]=np.where(valid,after.var(axis=0)-before.var(axis=0),0)
            second_form[j+25]=np.where(valid,(after-before).var(axis=0),0)
        issue.compare_all(U,second_form,1e-11)
        variables[title]=(U,second_form)
    for key,(x,y,v,prog,alt) in packets.items():
        meta=schedule()[key]
        axis=meta['tag'],meta['h']
        hist,second=history[axis],backup[axis]
        require(len(hist)==len(second)==old[key]['history'],'PRIOR')
        V=controls(key)
        U,T=variables[key.rsplit('_',1)[0]]
        require(len(V)==25 and nested[key]['controls']==list(score.CONTROLS),'CONTROLS')
        K,B=prog[47],alt[47]
        require(io.values_hash(K)==old[key]['forecasts']['1281'],'1281')
        nc=np.asarray(nested[key]['coef'])[:25,0,None,None]
        base=K*np.exp(nc*np.log(V/K))
        for j,arr in enumerate(base):
            require(io.values_hash(arr)==fixed[key]['forecasts'][str(1434+j)],'NESTED')
        a,c=combine(K,V,U,hist)
        b,k=check_ninth.combine(B,V,T,second)
        require(a.shape==(50,len(y),17) and c.shape==(50,19) and
                np.all((c[:,:2]>=LO)&(c[:,:2]<=HI)),'FORM')
        da,dr=compare(a,b,key)
        diff=issue.compare_all(c,k,1e-9)
        for inp,features,coef,out in [(K,U,c,a),(B,T,k,b)]:
            # Coefficients depend only on the closed histories. Poison only today's data.
            m=len(y)//2
            q=V.copy()
            q[:,m:]*=.41
            r=features.copy()
            r[:,m:]+=1.7
            p=inp.copy()
            p[m:]*=2.1
            g=coef[:,0,None,None]*np.tile(np.log(q/p),(2,1,1))+coef[:,1,None,None]*r
            compare((p*np.exp(g+coef[:,None,2:]))[:,:m],out[:,:m],'POISON')
        a.setflags(write=False)
        b.setflags(write=False)
        packets[key]=(x,y,v,a,b)
        training[key]=dict(parent=old[key]['forecasts']['1281'],controls=list(score.CONTROLS),
                           coef=c.tolist(),error=diff,issued=K.size,
                           u=io.values_hash(U),shift=np.log(a/np.tile(base,(2,1,1))).mean((1,2)).tolist())
        locks[key]=dict(labels=io.values_hash(y),forecasts={str(1534+i):io.values_hash(t) for i,t in enumerate(a)},
                        history=len(hist),abs=da,rel=dr)
        if 'Q' in meta['block']:
            hist.append((K,V,U,y))
            second.append((B,V,T,y))
        print('PERSONAL',key,flush=True)
    return packets,locks,training,entries
