"""Own end-to-end fake source/training/prediction; production is never imported."""
import copy
import math
import numpy as np
import pandas as pd
from types import SimpleNamespace
from . import train_source as source
from .train_filter import evaluate
from .train_solver import fit
from .train_refine import refine
from .train_predict import law,refilter,point,forecast
from .gradient_reference import fixture,objective,gradient
from .train_pure import batches
from .reference import make,stacked
from .train_audit import endpoints

OPTIONS=dict(gtol=1e-6,maxiter=500,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)


class Poison:
    def __float__(self):raise AssertionError('future/source-label numeric read')


def source_test():
    cut=np.datetime64('2015-02-01');rows=[]
    for day in pd.date_range('2014-01-01','2015-02-04',freq='B'):
        for i,name in enumerate(source.NAMES):
            value=math.exp(i/17+day.day/100)
            if day<pd.Timestamp('2014-06-09') or day>=pd.Timestamp(cut):value=Poison()
            rows.append((day,name,value,Poison(),Poison(),Poison()))
    frame=pd.DataFrame(rows,columns=['date','ticker','rv','Y','v','LJ'])
    prefix=source.prepare(frame,cut);assert prefix.status=='READY' and prefix.active.all()
    expected=frame[(frame.date>=pd.Timestamp('2014-06-09'))&(frame.date<pd.Timestamp(cut))]
    for i,name in enumerate(source.NAMES):
        own=expected[expected.ticker==name]
        own=own[~((own.date==pd.Timestamp('2015-01-20'))&(name=='IRAO'))]
        assert prefix.counts[i]==len(own)
        np.testing.assert_allclose(prefix.location[i],math.fsum(math.log(float(v)) for v in own.rv)/len(own),atol=2e-15,rtol=2e-15)
    assert prefix.key_counts.sum()==len(expected) and sum(prefix.counts)==len(expected)-1
    assert all(not b[1].flags.writeable and not b[2].flags.writeable for b in prefix.batches)
    bad=frame.copy();bad.loc[(bad.date==pd.Timestamp('2015-01-20'))&(bad.ticker=='IRAO'),'rv']=0.
    assert source.prepare(bad,cut).status=='SOURCE_DOMAIN_FAILURE'
    return prefix


def run():
    prefix=source_test();solutions=[]
    for n,days,seed in ((1,8,1931),(3,8,9921)):
        _,c,logs,known=fixture(n,days,seed);known[0]=True
        c=np.array([logs[:,i][known[:,i]].mean() for i in range(n)]);data=batches(logs,known)
        result=fit(data,c,0,days,1.37,OPTIONS);assert result['passed'],result
        for tag in ('diagonal','full'):
            saved=result[tag]
            np.testing.assert_allclose(saved['J'],objective(saved['theta'],c,logs,known,1.37),atol=2e-11,rtol=2e-11)
            np.testing.assert_allclose(saved['gradient'],gradient(saved['theta'],c,logs,known,1.37),atol=2e-9,rtol=2e-9)
            assert saved['free_gradient_inf']<=OPTIONS['gtol'] and saved['iterations']<=OPTIONS['maxiter']
        expected='FULL' if result['full']['J']<result['diagonal']['J'] else 'DIAGONAL'
        assert result['selected']==expected;solutions.append(dict(names=n,winner=expected))
        inputs=SimpleNamespace(cut=days,past_digest='a'*64,location=c,counts=known.sum(axis=0),pi=np.full((n,7),.5),batches=data)
        record=dict(prefix=dict(cut=days,past_digest='a'*64,counts=inputs.counts,pi=inputs.pi),result=result)
        assert endpoints(record,inputs,1.37,OPTIONS['gtol'])['passed']
        poisoned=copy.deepcopy(record);poisoned['result']['full']['gradient'][0]+=.01
        try:endpoints(poisoned,inputs,1.37,OPTIONS['gtol'])
        except AssertionError:pass
        else:raise AssertionError('corrupted primary endpoint accepted')
        if n==1:
            original=copy.deepcopy(result['diagonal']);original['theta'][0]+=1e-5
            original.update(status='PRECISION_OR_LINE_SEARCH_FAILURE',passed=False,iterations=10,objective_calls=12,scipy_status=2)
            corrected=refine(original,np.r_[np.arange(n),np.arange(2*n+1,len(original['theta']))],c,data,1.37,OPTIONS)
            assert corrected['passed'] and corrected['refinement_count']==1 and corrected['iterations']<=500
    theta,c,logs,known=fixture(3,4,7821);data=batches(logs,known);model=law(theta,c)
    mean,p,last=refilter(model,data);state=evaluate(theta,c,data,1.37)
    np.testing.assert_allclose(mean,state['mean'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(p,state['covariance'],atol=2e-11,rtol=2e-11)
    alpha,phi,q,stationary,h,r=model;direct=make(alpha,phi,q,h,r)
    for step in (1,5,22):
        np.testing.assert_allclose(point(model,mean,p,step),stacked(direct,logs,known,step)['point'],atol=2e-11,rtol=2e-11)
    value=forecast(model,mean,p,last,last+1,np.ones((3,7)),100,1e-13,1e-13)
    assert value['days']==22
    for column,horizon in enumerate((1,5,22)):
        np.testing.assert_allclose(value['forecast'][:,column],point(model,mean,p,horizon+1),atol=1e-11,rtol=1e-11)
    white=theta.copy();white[6:10]=0.
    white_model=law(white,c);wm,wp,wl=refilter(white_model,data)
    integrated=forecast(white_model,wm,wp,wl,wl+1,np.full((3,7),.5),500,1e-13,1e-13)
    exact=point(white_model,wm,wp,2)[:,None]
    assert np.all(abs(integrated['forecast']-exact)<=integrated['absolute_tail_bound']+1e-14)
    assert np.all(integrated['absolute_tail_bound']<=1e-13)
    assert np.all(integrated['absolute_tail_bound']<=1e-13*integrated['forecast'])
    try:forecast(model,mean,p,last,last+1,np.ones((3,7)),10,1e-13,1e-13)
    except ArithmeticError:pass
    else:raise AssertionError('tail cap silently truncated/renormalized')
    return dict(passed=True,source_keys=len(prefix.keys),own_solutions=solutions,
                own_refinement_tested=True,point_clock_tested=True,actual_source_reads=0,production_math_imports=0)


if __name__=='__main__':print(run())
