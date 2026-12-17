"""Independent invented-only delta-J checks; no historical readers/optimizers."""
import math
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import objective_delta as delta
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient import evaluate
from models_v2.gl3v.gibrid.dynamic_joint_a.gradient_data import prepare
from models_v2.gl3v.gibrid.dynamic_joint_a.parameters import decode,dimension
from docs.plany.gibrid.research_strategy_20261217.a_independent import reference as independent


def reference(theta,location,logs,known,tau):
    p=decode(theta,location)
    law=independent.make(p.alpha,p.phi,p.innovation,p.loading,p.measurement)
    return independent.stacked(law,logs,known)['nll_rv']+float(np.sum(theta**2))/(2*tau*tau)


def run():
    rng=np.random.default_rng(842);names=3;theta=np.zeros(dimension(names))
    theta[names:2*names]=[.2,-.1,.3]
    theta[2*names:3*names+1]=[-.4,.2,.6,-.3]
    theta[3*names+1:4*names+1]=[-.5,-.4,-.7]
    theta[4*names+1:]=[-.4,.03,-.3,-.05,.02,-.6]
    location=np.array([-.8,.2,-.3]);tau=1.
    logs=rng.normal(size=(8,names));known=np.zeros(logs.shape,bool)
    known[0]=[1,0,1];known[2]=[0,1,1];known[6]=[1,1,1]
    batches=[(day,[(int(i),'POSITIVE',math.exp(float(logs[day,i]))) for i in np.flatnonzero(known[day])]) for day in (0,1,2,5,6,7)]
    prepared=prepare(batches,names);base=delta.anchor(theta,location,prepared,tau)
    assert delta.difference(theta,base)==0.
    original=evaluate(theta,location,prepared,tau)
    np.testing.assert_allclose(original['J'],reference(theta,location,logs,known,tau),atol=2e-13,rtol=0.)
    largest=0.;derivative=0.
    for _ in range(5):
        direction=rng.normal(size=len(theta));direction/=np.linalg.norm(direction)
        for step in (1e-2,1e-4,1e-6):
            value=delta.difference(theta+step*direction,base)
            truth=reference(theta+step*direction,location,logs,known,tau)-reference(theta,location,logs,known,tau)
            largest=max(largest,abs(value-truth))
            assert abs(value-truth)<5e-13
        step=1e-4
        slope=(delta.difference(theta+step*direction,base)-delta.difference(theta-step*direction,base))/(2*step)
        truth=float(direction @ original['gradient'])
        derivative=max(derivative,abs(slope-truth));assert abs(slope-truth)<2e-8
    # Unit/location shift adds a constant RV Jacobian to J, not to delta J.
    shift=np.array([2.,-3.,1.]);scaled=[(day,[(i,k,v*math.exp(float(shift[i]))) for i,k,v in marks]) for day,marks in batches]
    other=delta.anchor(theta,location+shift,prepare(scaled,names),tau)
    trial=theta+rng.normal(0,.01,len(theta))
    assert abs(delta.difference(trial,base)-delta.difference(trial,other))<3e-14
    # Instrument the actual corrective wrapper: one bounded continuation,
    # callback recentering preserves the SAME function and original certificate.
    from unittest.mock import patch
    from types import SimpleNamespace
    from models_v2.gl3v.gibrid.dynamic_joint_a import centered_step
    options=dict(gtol=1e-7,maxiter=2000,xrtol=0.,c1=1e-4,c2=.9,
                 certificate_atol=2e-9,certificate_rtol=2e-9)
    previous=dict(status='PRECISION_OR_LINE_SEARCH_FAILURE',scipy_status=2,
        original_certificate_equal=True,J=original['J'],theta=theta,
        gradient=original['gradient'],iterations=244,objective_calls=251)
    def optimizer(objective,start,method,jac,callback,options):
        assert method=='BFGS' and jac is True and options['maxiter']==1756
        d=np.zeros(len(start));d[0]=.001
        for number in (0,1,2):
            x=start+number*d;value,gradient=objective(x)
            truth=reference(x,location,logs,known,tau)-reference(theta,location,logs,known,tau)
            assert abs(value-truth)<5e-13
            np.testing.assert_allclose(gradient,evaluate(x,location,prepared,tau)['gradient'],atol=2e-13,rtol=0.)
            callback(x)
            repeated,_=objective(x);assert abs(repeated-value)<5e-14
        return SimpleNamespace(success=False,status=2,nit=3,x=x)
    with patch.object(centered_step,'minimize',side_effect=optimizer):
        checked=centered_step.refine(previous,np.arange(len(theta)),location,prepared,tau,options)
    assert checked['total_iterations']==247 and checked['remaining_budget_at_start']==1756
    assert not checked['passed'] and checked['original_certificate_equal']
    assert checked['objective_unchanged'] and not checked['local_minimum_claimed']
    print('PASS independent stacked-Gaussian delta/directional/offset + bounded recentering wrapper;',largest,derivative)


if __name__=='__main__':run()
