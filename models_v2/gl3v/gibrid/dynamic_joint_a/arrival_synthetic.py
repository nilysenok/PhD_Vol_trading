"""Invented fixtures only for arrival DP, strict target clock and residual bound."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import json,math,sys
import numpy as np
from .parameters import decode,dimension
from .maths import point_mean
from .tail import log_point_mean,log_mean_sup
from .arrival import integrate,advance,weekday,IntegrationStop,HORIZONS


def fixture(n):
    theta=np.zeros(dimension(n));theta[n:2*n]=.2;theta[2*n:3*n+1]=-.4
    theta[3*n+1:4*n+1]=-2.
    p=decode(theta,np.linspace(-2.,-1.,n));m=np.linspace(-.2,.3,n+1)
    P=np.eye(n+1)*.1;P[0,1]=P[1,0]=.02
    return p,m,P


def main():
    p,m,P=fixture(2);origin=4;last=origin-1;pi=np.ones((2,7))
    out=integrate(p,m,P,last,origin,pi,1e-12,1e-12,30)
    for j,h in enumerate(HORIZONS):np.testing.assert_allclose(out['forecasts'][:,j],point_mean(p,m,P,h+1),atol=1e-14,rtol=1e-14)
    assert out['days_used']==22 and out['mean_vectors_evaluated']==22 and not out['renormalized']
    np.testing.assert_array_equal(out['tail_probability'],0.)
    assert weekday(origin)==0
    pi[:]=0.;pi[:,0]=1.
    weekly=integrate(p,m,P,last,origin,pi,1e-12,1e-12,160)
    assert weekly['days_used']==154
    for j,h in enumerate(HORIZONS):np.testing.assert_allclose(weekly['forecasts'][:,j],point_mean(p,m,P,7*h+1),atol=1e-14,rtol=1e-14)
    constant=np.zeros(dimension(2));cp=decode(constant,np.zeros(2));cm=np.zeros(3);cP=np.zeros((3,3))
    level=integrate(cp,cm,cP,last,origin,np.ones((2,7)),1e-12,1e-12,30)['forecasts']
    np.testing.assert_allclose(level[:,0],level[:,1]);np.testing.assert_allclose(level[:,1],level[:,2])
    # Full2^8 reference for counts and per-day first-arrival masses.
    rng=np.random.default_rng(8142);pi=rng.uniform(.1,.8,(2,7));counts=np.full((2,22),-np.inf);counts[:,0]=0.
    for d in range(1,9):
        counts,arrivals,tail=advance(counts,pi[:,weekday(origin+d)])
        for i in range(2):
            enumerated=np.zeros(22);hits=np.zeros(3)
            for bits in product((0,1),repeat=d):
                prob=math.prod(pi[i,weekday(origin+t+1)] if bit else 1-pi[i,weekday(origin+t+1)] for t,bit in enumerate(bits))
                enumerated[sum(bits)]+=prob
                for j,h in enumerate(HORIZONS):
                    if bits[-1] and sum(bits)==h:hits[j]+=prob
            np.testing.assert_allclose(np.exp(counts[i]),enumerated,atol=2e-15,rtol=0)
            np.testing.assert_allclose(np.exp(arrivals[i]),hits,atol=2e-15,rtol=0)
            np.testing.assert_allclose(np.exp(tail[i]),[enumerated[:h].sum() for h in HORIZONS],atol=2e-15,rtol=0)
    # Negative-binomial weighted sum, independent of the primary DP.
    probability=.4;pi=np.full((2,7),probability);out=integrate(p,m,P,last,origin,pi,1e-10,1e-10,1000);D=out['days_used']
    reference=np.zeros((2,3))
    for d in range(1,D+400):
        daily=point_mean(p,m,P,d+1)
        for j,h in enumerate(HORIZONS):
            if d>=h:reference[:,j]+=math.comb(d-1,h-1)*probability**h*(1-probability)**(d-h)*daily
    difference=abs(reference-out['forecasts']);bound=np.exp(out['log_error_bound'])
    assert (difference<=bound+2e-14).all()
    for j,h in enumerate(HORIZONS):
        tail=math.fsum(math.comb(D,k)*probability**k*(1-probability)**(D-k) for k in range(min(h,D+1)))
        np.testing.assert_allclose(out['tail_probability'][:,j],tail,atol=1e-14,rtol=1e-12)
    upper=log_mean_sup(p,m,P)
    for d in range(1,500):assert (log_point_mean(p,m,P,d)<=upper+1e-14).all()
    assert (out['log_relative_error_bound']<=math.log(1e-10)).all()
    try:integrate(p,m,P,last,origin,np.full((2,7),.01),1e-12,1e-12,1)
    except IntegrationStop as e:assert 'RESOURCE_CAP' in str(e)
    else:raise AssertionError('Partial forecast returned')
    huge=decode(np.zeros(dimension(2)),np.full(2,1000.))
    try:integrate(huge,cm,cP,last,origin,np.full((2,7),1e-200),1e-12,1e-12,2)
    except IntegrationStop as e:assert 'RESOURCE_CAP' in str(e)
    else:raise AssertionError('Underflow falsely certified')
    try:integrate(huge,cm,cP,last,origin,np.ones((2,7)),1e-12,1e-12,30)
    except IntegrationStop as e:assert 'OVERFLOW' in str(e)
    else:raise AssertionError('Infinite forecast returned')
    for invalid in (np.zeros((2,7)),np.full((2,7),np.nan)):
        try:integrate(p,m,P,last,origin,invalid,1e-12,1e-12,30)
        except ValueError:pass
        else:raise AssertionError('Invalid clock accepted')
    try:integrate(p,m,P,origin,origin,pi,1e-12,1e-12,30)
    except ValueError:pass
    else:raise AssertionError('Current-day state accepted')
    p17,m17,P17=fixture(17);large=integrate(p17,m17,P17,last,origin,np.ones((17,7)),1e-12,1e-12,30)
    assert large['forecasts'].shape==(17,3) and large['mean_vectors_evaluated']==22
    root=Path(__file__).parent
    files=('tail.py','arrival.py','arrival_synthetic.py')
    report=dict(passed=True,scope='SYNTHETIC_ONLY_RANDOM_PERSONAL_TARGET',fixed_horizons=list(HORIZONS),exact_count_enumeration_days=8,
        NB_reference=True,strict_after_origin=True,today_key_not_counted=True,point_mark_not_accumulation=True,
        uniform_log_sup_bound=True,resource_STOP_not_partial=True,log_tail_underflow_guard=True,names17=True,
        source_adapter=False,actual_source_reads=0,actual_fits=0,parameter_posterior_integrated=False,
        source_sha256={n:sha256((root/n).read_bytes()).hexdigest() for n in files})
    path=root/'ARRIVAL_REPORT.json'
    if '--check' in sys.argv:assert json.loads(path.read_text())==report
    else:
        with path.open('x') as stream:json.dump(report,stream,sort_keys=True,indent=2);stream.write('\n')
    print('PASS synthetic arrival/countDP/strictclock/pointmean/suptail/logrange/resourceSTOP/17x3; source0')


if __name__=='__main__':main()
