"""Invented-only clock/information contrast; no actual theta, RV or forecast reads."""
import numpy as np
from ..dynamic_joint_a.parameters import decode,dimension
from ..dynamic_joint_a.maths import propagated,point_mean
from ..dynamic_joint_a.arrival import integrate,HORIZONS,IntegrationStop
from ..dynamic_joint_a.filter import begin,receive,posterior
from .adapter import issue,current_batch


def main():
    n=2;theta=np.zeros(dimension(n));theta[n:2*n]=(.3,.4)
    theta[2*n:3*n+1]=(.7,.5,.4);theta[3*n+1:4*n+1]=-2.
    p=decode(theta,np.array([-1.,-.7]));mean=np.array([.2,-.1,.1]);cov=np.eye(3)*.2
    origin=8;last=origin-3;pi=np.ones((n,7))
    tail=dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=1000)
    held=integrate(p,mean,cov,last,origin,pi,**tail)
    empty=issue(p,mean,cov,last,origin,(),pi,tail)
    np.testing.assert_allclose(empty['forecasts'],held['forecasts'],atol=1e-13,rtol=1e-13)
    prior_m,prior_p=propagated(mean,cov,p,origin-last)
    np.testing.assert_allclose(empty['state_mean'],prior_m,atol=1e-14,rtol=1e-14)
    np.testing.assert_allclose(empty['state_covariance'],prior_p,atol=1e-14,rtol=1e-14)
    for h in HORIZONS:
        np.testing.assert_allclose(empty['forecasts'][:,HORIZONS.index(h)],point_mean(p,mean,cov,origin-last+h),atol=1e-13,rtol=1e-13)
    marks=((0,'POSITIVE',2.),(1,'POSITIVE',1.8))
    dated=[(origin,*mark) for mark in marks]
    batch=current_batch(dated+[(origin+1,0,'POSITIVE',object())],origin)
    assert batch==marks and current_batch(dated+[(origin+50,0,'POSITIVE',object())],origin)==batch
    late=issue(p,mean,cov,last,origin,batch,pi,tail)
    state=receive(p,begin(p,last,mean,cov),origin,marks);m,P=posterior(p,state)
    for h in HORIZONS:
        # Today's observed key is NOT first future key: one transition for h1.
        np.testing.assert_allclose(late['forecasts'][:,HORIZONS.index(h)],point_mean(p,m,P,h),atol=1e-13,rtol=1e-13)
    assert not np.allclose(late['forecasts'],empty['forecasts'])
    assert late['origin']==origin and late['state_day']==origin and late['current_marks']==2
    assert late['days_used']==22 and late['last_integrated_day']==origin+22
    assert late['fit_run'] is False and late['pi_refitted'] is False
    assert not late['renormalized'] and not late['source_adapter']
    # Weekday random key axis keeps the same origin; no STATE9(origin+1) surrogate.
    pi=np.full((n,7),.55)
    mixed=issue(p,mean,cov,last,origin,(),pi,tail)
    old=integrate(p,mean,cov,last,origin,pi,**tail)
    np.testing.assert_allclose(mixed['forecasts'],old['forecasts'],atol=3e-13,rtol=3e-13)
    try:issue(p,mean,cov,origin,origin,(),pi,tail)
    except ValueError:pass
    else:raise AssertionError('Current state silently treated as strict-past input')
    try:issue(p,mean,cov,last,origin,((0,'POSITIVE',1.),(0,'POSITIVE',2.)),pi,tail)
    except ValueError:pass
    else:raise AssertionError('Current RV counted twice')
    try:issue(p,mean,cov,last,origin,(),pi,{**tail,'max_days':1})
    except IntegrationStop:pass
    else:raise AssertionError('Partial uncertified forecast returned')
    print('PASS LATE same-theta/pi: empty semigroup==held9, actual current filter, strictfuture point targets, tails; actual0')


if __name__=='__main__':main()
