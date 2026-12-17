"""Pure tests for stable differences and one bounded precision-triggered stage."""
import numpy as np
from .synthetic import fixture
from .gradient_data import prepare
from .gradient import evaluate
from .objective_delta import anchor,difference
from .centered_step import once


def run():
    t,c=fixture(3);data=prepare([(d,[(i,'POSITIVE',float(np.exp(.2*np.sin(d+i)))) for i in range(3)]) for d in range(6)],3)
    base=anchor(t,c,data,1.);value=evaluate(t,c,data,1.);direction=np.linspace(-.3,.3,len(t))
    assert difference(t,base)==0.
    for scale in (.01,.001,1e-5):
        trial=t+scale*direction
        assert abs(difference(trial,base)-(evaluate(trial,c,data,1.)['J']-value['J']))<2e-11
    h=1e-5;fd=(difference(t+h*direction,base)-difference(t-h*direction,base))/(2*h)
    assert abs(fd-np.dot(value['gradient'],direction))<2e-9
    t=np.zeros(6);c=np.array([0.]);d=prepare([(k,[(0,'POSITIVE',float(np.exp(.1*np.sin(k))))]) for k in range(12)],1)
    original=evaluate(t,c,d,1.);free=np.array([0,3,4,5])
    previous=dict(status='PRECISION_OR_LINE_SEARCH_FAILURE',scipy_status=2,passed=False,
        original_certificate_equal=True,J=original['J'],theta=t,gradient=original['gradient'],iterations=244,objective_calls=251)
    options=dict(gtol=1e-7,maxiter=2000,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)
    result=once(t,free,c,d,1.,options,resume=previous)
    assert result['passed'] and result['free_gradient_inf']<=1e-7 and result['total_iterations']<=2000
    assert result['remaining_budget_at_start']==1756 and result['original_stage']['iterations']==244
    nontrigger=dict(previous,status='MAXITER',scipy_status=1)
    assert once(t,free,c,d,1.,options,resume=nontrigger)['status']=='MAXITER'
    print('PASS pure centered delta and one precision trigger; original g',result['free_gradient_inf'],'total',result['total_iterations'])


if __name__=='__main__':run()
