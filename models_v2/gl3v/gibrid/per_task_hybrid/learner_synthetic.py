"""Invented-only objective/gradient/clock checks and bounded scaling benchmark."""
from time import perf_counter
import json
import numpy as np
from .learner_objective import evaluate,kkt_mapping


def fixture(per_task,k=3):
    epoch,name,h=np.meshgrid(np.arange(per_task),np.arange(17),[1,5,22],indexing='ij')
    epoch,name,h=(v.ravel() for v in (epoch,name,h));origin=4*epoch
    x=np.column_stack([np.sin((name+1)*(epoch+1)/(d+2))+h/30 for d in range(k)])
    scale=np.ones_like(x);scale[:51]=0. # No past dispersion at initial issue.
    return dict(name=name,h=h,origin=origin,target=origin+1,receipt=2*(origin+2),
        cohort=np.zeros(len(name),int),known=np.ones(len(name),bool),context=x,scale=scale,
        ratio=1.2+.15*np.sin(name+epoch+h))


def settings(k):
    # Invented fixture constants are NOT actual learner hyperparameters.
    return dict(anchor_mass=.8,l1=.03,l2=.12,lp=.07,center=np.ones(k+4)*.2,
        p_center=1.4,time_unit=9.)


def main():
    k=3;rows=fixture(6,k);theta=np.r_[[.2,.3,.1],.2,1.4,[.2,.4,.6]];args=settings(k)
    result=evaluate(rows,(0,1),30,theta,**args);fd=[]
    for j in range(len(theta)):
        shift=np.zeros_like(theta);shift[j]=1e-5
        plus=evaluate(rows,(0,1),30,theta+shift,**args)['objective']
        minus=evaluate(rows,(0,1),30,theta-shift,**args)['objective']
        fd.append((plus-minus)/(2e-5))
    assert np.allclose(fd,result['gradient'],atol=2e-8,rtol=2e-7)
    boundary=theta.copy();boundary[0]=0.;boundary[k+2]=0.;boundary[k+1]=1.
    edge=evaluate(rows,(0,1),30,boundary,**args)
    assert np.isfinite(edge['gradient']).all()
    for j in (0,k+1,k+2):
        shift=np.zeros_like(theta);shift[j]=1e-7
        right=(evaluate(rows,(0,1),30,boundary+shift,**args)['objective']-edge['objective'])/1e-7
        assert np.isclose(right,edge['gradient'][j],atol=3e-7,rtol=3e-6)
    g=np.zeros_like(theta);g[0]=3;g[k+1]=2
    assert not kkt_mapping(boundary,g,k).any() # Nonzero free gradient at valid lower bound.
    assert kkt_mapping(boundary,-g,k).any()
    # Own target is not a donor; later eligible b may use it only after receipt.
    changed={**rows,'ratio':rows['ratio'].copy()};changed['ratio'][0]=50.
    altered=evaluate(changed,(0,1),30,theta,**args)
    assert altered['means'][0]==result['means'][0]==1 and altered['means'][1]!=result['means'][1]
    # A row outer-mature at cut can remain unavailable at earlier inner origins.
    delayed={**rows,'receipt':rows['receipt'].copy()};delayed['receipt'][1]=49
    delayed_poison={**delayed,'ratio':rows['ratio'].copy()};delayed_poison['ratio'][1]=80.
    left=evaluate(delayed,(0,1),30,theta,**args);right=evaluate(delayed_poison,(0,1),30,theta,**args)
    assert np.array_equal(left['means'][:6],right['means'][:6])
    unknown={**rows,'known':rows['known'].copy(),'ratio':rows['ratio'].copy()}
    unknown['known'][2]=False;unknown['ratio'][2]=np.nan
    assert np.isfinite(evaluate(unknown,(0,1),30,theta,**args)['objective'])
    benchmark=[]
    for n in (8,16,32):
        fake=fixture(n,k);start=perf_counter();pairs=0
        for name in range(17):
            for h in (1,5,22):pairs+=evaluate(fake,(name,h),4*n+3,theta,**args)['pairs']
        benchmark.append(dict(rows=len(fake['name']),tasks=51,pairs=pairs,seconds=perf_counter()-start))
    print(json.dumps(dict(passed=True,gradient_max_abs=float(np.max(np.abs(np.array(fd)-result['gradient']))),
        benchmark=benchmark,source_reads=0,optimizer_runs=0,production_budget_proved=False),indent=2))


if __name__=='__main__':main()
