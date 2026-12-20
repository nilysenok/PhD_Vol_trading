"""DEV opportunity only. No timing rule or future-informed coefficient is released."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from . import issue,third,fifth
from .runner import HERE,ref,require,score,io
from .audit import audit
from .target_dispersion import signals,synthetic


def certify(r,w,z,u):
    # Optimize over the unit square after b=2c-1.
    log=np.log(r)+u
    def objective(x):
        d=log-x[0]*z-2*x[1]*u
        val=np.expm1(d)
        require(np.isfinite(val).all() and np.isfinite(d).all(),'FINITE')
        return np.sum(w*(val-d)),np.array([-np.sum(w*val*z),-2*np.sum(w*val*u)])
    result=minimize(objective,[.5,.5],method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*2,
                    options=dict(ftol=1e-15,gtol=1e-13,maxiter=180))
    x=np.clip(result.x,0,1)
    val,g=objective(x)
    a,b=x[0],2*x[1]-1
    v=r/np.exp(a*z+b*u)
    check=np.sum(w*(v-1.-np.log(v)))
    grad=np.array([np.sum(w*(1.-v)*f) for f in (z,u)])
    lower=val+np.minimum(-x*g,(1-x)*g).sum()
    low2=check+min(-a*grad[0],(1-a)*grad[0])+min((-1-b)*grad[1],(1-b)*grad[1])
    err=max(abs(low2-lower),abs(check-val),abs(grad*[1,2]-g).max())
    require(err<1e-11 and np.isfinite(lower) and lower<=val+1e-12,'CERTIFICATE')
    return lower,val,err


def test():
    synthetic()
    z=np.array([.6,.3,-.4,-.08])
    t=np.array([.1,.2,-.01,-.05])
    for a,b in [(0.,-1.),(1.,1.),(.19,-.7),(.6,.4)]:
        lo,hi,_=certify(np.exp(z*a+t*b),np.ones(4)/4,z,t)
        assert lo<1e-10 and hi<1e-10


def run():
    test()
    for name in ['target_bound.py','target_dispersion.py','NEXT1534.md','SWITCH.md','ANALYSIS8.md']:
        ref.frozen(HERE/name)
    audit(8)
    packets,locks,details,entries=third.release()
    for name,value in [('TRAIN',details),('LOCK',locks)]:
        require(value==json.loads((HERE/'results3'/f'{name}.json').read_text()),'PARENT')
    fifth.alignment(entries)
    ledger=pd.read_csv(HERE/'results3/ledger.csv',float_precision='round_trip')
    ref_table=ledger[ledger['round']==1281].set_index(['branch','block','h'])
    def controls(key):
        bank=dict(packets[key][0])
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as src:
            bank.update(dict(zip(src['rules'],src['forecasts'])))
        return np.stack([bank[name] for name in score.CONTROLS])
    rows=[]
    for title in sorted({k.rsplit('_',1)[0] for k in packets}):
        branch,block=title.split('_')
        trio=[f'{title}_{h}' for h in (1,5,22)]
        _,keys,s,_,_,_=entries[trio[0]]
        require(all(np.array_equal(s,entries[k][2]) for k in trio),'GRID')
        live,n=fifth.support(keys,s.astype(int))
        banks=[controls(k) for k in trio]
        U,valid=signals(banks[0],banks[1],live)
        require(n[0]==valid.sum() and U.shape==(50,len(s),17),'SUPPORT')
        p=fifth.positions(live,4)
        require(np.array_equal(valid,p>=0),'CLOCK')
        # Independent check on all real cells by explicit exclusion and lag.
        now=np.log(banks[0])
        old=np.log(np.take_along_axis(banks[1],np.maximum(0,p)[None],axis=1))
        for j in range(25):
            before=np.delete(old,j,axis=0)
            after=np.delete(now,j,axis=0)
            a=after.var(axis=0)-before.var(axis=0)
            b=(after-before).var(axis=0)
            require(abs(np.where(valid,a,0)-U[j]).max()<1e-11 and
                    abs(np.where(valid,b,0)-U[j+25]).max()<1e-11,'DESIGN')
        for key,V,h in zip(trio,banks,(1,5,22)):
            x,y,v,parent,alt=packets[key]
            K=parent[47]
            require(io.values_hash(K)==locks[key]['forecasts']['1281'],'1281')
            base=ref_table.loc[branch,block,h]
            best=base.loss-base.gap
            ok=y>0
            w=(ok/(ok.sum(axis=0)*17))[ok]
            r=y[ok]/K[ok]
            for i,arr in enumerate(U):
                j=i%25
                z=np.log(V[j][ok]/K[ok])
                low,high,err=certify(r,w,z,arr[ok])
                require(low<=base.loss+1e-10,'ORIGIN')
                rows.append(dict(branch=branch,block=block,h=h,source=score.CONTROLS[j],
                                 kind='change' if i<25 else 'news',low=low-best,high=high-best,
                                 error=err,eligible=n[0],cells=K.size,possible=int(low<=best+1e-10)))
    u=pd.DataFrame(rows)
    require(len(u)==2700,'COUNT')
    out=HERE/'target_limits.csv'
    if sys.argv[1:]==['--write']:
        with out.open('x') as stream:
            stream.write(u.to_csv(index=False))
    assert out.read_text()==u.to_csv(index=False)
    print('PASS 2700 convex certificates',u.error.max(),(u.high-u.low).max())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    run()
