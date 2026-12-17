"""Artificial log-coordinate translation proof; no source readers or optimizer."""
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np


def centered(x,w):return x-np.sum(w[:,None]*x,axis=0)/w.sum()


def main():
    n=23;ell=np.linspace(-2,3,n);r=np.sin(np.arange(n)/3.)
    x=np.column_stack((ell,r));w=np.arange(1,n+1,dtype=float)
    shift=np.array([np.log(100.),np.log(.01)-np.log(100.)])
    a=centered(x,w);b=centered(x+shift,w)
    np.testing.assert_allclose(a,b,atol=5.e-15,rtol=0)
    # Any fixed coefficients, penalized intercept and multiplicative cap see same X.
    X=np.column_stack((np.ones(n),a,a[:,0]**2))
    Y=np.column_stack((np.ones(n),b,b[:,0]**2))
    beta=np.array([.2,-.3,.4,.1]);rho=np.linspace(.3,2,n);pen=np.arange(1,5,dtype=float)
    def evaluate(design):
        u=np.einsum('np,p->n',design,beta,optimize=False)
        objective=np.dot(w,rho*np.exp(-u)+u)+.5*np.dot(pen,beta*beta)
        return objective,np.exp(np.clip(u,-.5,.5))
    oa,fa=evaluate(X);ob,fb=evaluate(Y)
    np.testing.assert_allclose(oa,ob,atol=2.e-13,rtol=0)
    np.testing.assert_allclose(fa,fb,atol=5.e-15,rtol=0)
    # Absorbing the same shift into penalized intercept would change the penalty.
    alpha,gamma,translation=0.,1.,1.
    assert alpha*alpha+gamma*gamma != (alpha-gamma*translation)**2+gamma*gamma
    # Old bounded shape is exactly tanh(log quote contrast), not another information set.
    v1=np.exp(ell);v2=np.exp(ell+r)
    np.testing.assert_allclose((v2*v2-v1*v1)/(v2*v2+v1*v1),np.tanh(r),atol=5.e-16)
    result=dict(passed=True,actual_source_values=0,model_reads=0,fit=False,
        independent_common_weighted_center=True,constant_scale_invariance=True,
        penalized_intercept_absorption_insufficient=True,tanh_same_information=True,
        model_HP_or_tolerances_registered=False,source_model_admission=False,predictor_admission=False)
    Path(__file__).with_name('translation_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: artificial common-center invariance; no source quotes/fit/HP registration')


if __name__=='__main__':
    with patch('numpy.load',side_effect=AssertionError('source payload forbidden')):main()
