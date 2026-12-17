"""Finite-difference TEST only: production derivatives are fully analytic."""
import numpy as np
from .synthetic import fixture
from .gradient_data import prepare
from .gradient import evaluate
from .objective import evaluate as literal


def run():
    errors=[]
    for m in (1,3):
        theta,c=fixture(m);batches=[(0,[(i,'POSITIVE',.8+i/3) for i in range(m)]),
            (1,[(0,'MISSING',None)]),(3,[(i,'POSITIVE',1.2+i/5) for i in range(m)])]
        data=prepare(batches,m);a=evaluate(theta,c,data,tau=1.37)
        b=literal(theta,c,batches,tau=1.37)
        np.testing.assert_allclose(a['J'],b['J'],atol=2e-13,rtol=0.)
        for j in range(len(theta)):
            h=2e-5;x=theta.copy();y=theta.copy();x[j]+=h;y[j]-=h
            fd=(literal(x,c,batches,tau=1.37)['J']-literal(y,c,batches,tau=1.37)['J'])/(2*h)
            errors.append(abs(fd-a['gradient'][j]))
        assert a['chol_calls']==2 and a['observation_count']==2*m
        assert not a['gradient'].flags.writeable
        # Pure causal cache check: mutating original fake batch cannot change cache.
        original=a['J'];batches[0][1].append((0,'INVALID',None))
        assert evaluate(theta,c,data,tau=1.37)['J']==original
    assert max(errors)<2e-8
    theta,c=fixture(17);data=prepare([(0,[(i,'POSITIVE',1.+i/20) for i in range(17)]),
        (2,[(i,'POSITIVE',.9+i/25) for i in range(17)])],17)
    a=evaluate(theta,c,data,tau=1.37)
    assert a['gradient'].shape==(222,) and np.isfinite(a['gradient']).all()
    try:prepare([(0,[]),(0,[])],1)
    except ValueError:pass
    else:raise AssertionError('split batch accepted')
    empty=prepare([(0,[(0,'ZERO',0.)]),(1,[(0,'MISSING',None)])],1)
    t,c=fixture(1);a=evaluate(t,c,empty,tau=1.37)
    np.testing.assert_array_equal(a['gradient'],t/1.37**2);assert a['chol_calls']==0
    print('PASS: original J, analytic gradients/FD toy, immutable cache, masks,222coords; maxFD',max(errors))


if __name__=='__main__':run()
