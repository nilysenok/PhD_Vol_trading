"""Interval certificate from a supporting hyperplane. Uses no new forecast procedure."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from . import issue,third,sixth,sync
from .runner import HERE,ref,require,score,io
from .audit import audit


def bracket(r,w,z,t):
    p=z*(1-t)*.5
    q=z*(1+t)*.5
    log=np.log(r)
    def f(x):
        d=log-p*x[0]-q*x[1]
        a=np.expm1(d)
        return np.sum(w*(a-d)),np.array([-np.sum(w*a*p),-np.sum(w*a*q)])
    # Exact endpoint when a corner has the normal-cone sign. For any other
    # estimate the tangent bound stays valid even if the optimizer fails.
    corner=''
    for init,label in [([1.,1.],'V'),([0.,0.],'K'),([0.,1.],'B'),([1.,0.],'A')]:
        x=np.array(init)
        _,g=f(x)
        if ((1-2*x)*g>=0).all():
            corner=label
            break
    if not corner:
        result=minimize(f,[.5,.5],method='L-BFGS-B',jac=True,bounds=[(0.,1.)]*2,
                        options=dict(ftol=1e-15,gtol=1e-12,maxiter=150))
        x=np.clip(result.x,0,1)
    val,grad=f(x)
    ratio=r/np.exp(.5*z*((1.-t)*x[0]+(1.+t)*x[1]))
    other=np.sum(w*(ratio-1.-np.log(ratio)))
    alternative=np.stack([np.sum(w*z*(1.+sgn*t)*(1-ratio))*.5 for sgn in (-1,1)])
    error=max(abs(other-val),abs(grad-alternative).max())
    require(error<1e-11 and np.isfinite(grad).all(),'VERIFY')
    lower=val+np.minimum(-x*grad,(1-x)*grad).sum()
    return lower,val,error,corner


def test():
    z=np.array([.5,-.4,.75,-.6])
    t=np.array([1.,1.,-1.,-1.])
    w=np.full(4,.25)
    for a,b in [(0,0),(.25,.7),(1,1)]:
        r=np.exp(.5*z*((1.-t)*a+(1.+t)*b))
        lo,hi,_,_=bracket(r,w,z,t)
        assert lo<=1e-11 and hi<1e-10
    for mult,label in [(2.,'V'),(-1.,'K')]:
        assert bracket(np.exp(mult*z),w,z,t)[-1]==label


def run():
    test()
    for name in ('feasibility.py','FEASIBILITY.md','NEXT.md','REFERENCE1445.json'):
        ref.frozen(HERE/name)
    audit(7)
    bank,info=sync.material()
    assert info==json.loads((HERE/'SUPPORT.json').read_text())
    packets,locks,details,entries=third.release()
    for name,value in [('TRAIN',details),('LOCK',locks)]:
        assert value==json.loads((HERE/'results3'/f'{name}.json').read_text())
    l=pd.read_csv(HERE/'results3/ledger.csv',float_precision='round_trip')
    ref_table=pd.read_csv(HERE.parent/'deep_842/data_polish2/ledger.csv',float_precision='round_trip')
    rows=[]
    for row in l[l['round']==1281].itertuples():
        key=f'{row.branch}_{row.block}_{row.h}'
        x,y,v,parent,alt=packets[key]
        K=parent[47]
        require(io.values_hash(K)==locks[key]['forecasts']['1281'] and io.values_hash(y)==locks[key]['labels'],'LOCK')
        prices=dict(x)
        with np.load(issue.OLD/'native'/(key+'.npz'),allow_pickle=False) as file:
            prices.update(dict(zip(file['rules'],file['forecasts'])))
        C,F,_=sixth.past(bank[row.branch],entries[key][2].astype(int))
        sync.check(C,F)
        valid=y>0
        w=(valid/(17*valid.sum(0)))[valid]
        r=y[valid]/K[valid]
        avg=np.nansum(C[0],axis=1)/np.maximum(1,np.isfinite(C[0]).sum(axis=1))
        factors=[np.nan_to_num(C[4]),np.broadcast_to(avg[:,None],K.shape)]
        best=row.loss-row.gap
        actual=ref_table[(ref_table.branch==row.branch)&(ref_table.block==row.block)&(ref_table.h==row.h)]
        require(len(actual)==26 and abs(best-actual[actual.rule!='B'].loss.min())<1e-11,'REFERENCE')
        for label,t0 in zip(('others','cosine'),factors):
            t=np.clip(t0[valid],-1.,1.)
            for name in score.CONTROLS:
                V=prices[name]
                lo,hi,err,corner=bracket(r,w,np.log(V[valid]/K[valid]),t)
                vloss=actual.loc[actual.rule==name,'loss'].iloc[0]
                require(lo<=min(row.loss,vloss)+1e-10 and lo<=hi+1e-12,'BOUND')
                if corner=='V':
                    require(abs(hi-vloss)<1e-11,'V')
                tied=corner=='V' and name==row.best_control
                possible=int(lo-best<=1e-10 and not tied)
                rows.append(dict(branch=row.branch,block=row.block,h=row.h,signal=label,extra=name,
                                 low=lo-best,high=hi-best,error=err,tie=int(tied),possible=possible))
    df=pd.DataFrame(rows)
    require(len(df)==2700,'COUNT')
    p=HERE/'capacity.csv'
    out=df.to_csv(index=False)
    if sys.argv[1:]==['--write']:
        with p.open('x') as stream:
            stream.write(out)
    assert p.read_text()==out
    print('PASS 2700 convex certificates, max error',df.error.max(),'max width',(df.high-df.low).max())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    run()
