"""Invented fixtures only; no source, fit, numeric card or historical labels."""
import math
import numpy as np
from .parameters import dimension,decode,null_embedding
from .filter import begin,receive,posterior,advance
from .maths import point_mean
from .objective import evaluate


def fixture(m=3):
    t=np.zeros(dimension(m));t[m:2*m]=np.linspace(.1,.3,m)
    t[2*m:3*m+1]=np.linspace(-.2,.4,m+1)
    t[3*m+1:4*m+1]=-.7;pos=4*m+1
    for i in range(m):
        for j in range(i+1):
            t[pos]=-.5 if i==j else .04*(i+j+1);pos+=1
    return t,np.linspace(-.3,.4,m)


def run():
    t,c=fixture();p=decode(t,c);initial=begin(p,0)
    whole=receive(p,initial,0,[(0,'POSITIVE',.7),(1,'POSITIVE',1.8),(2,'POSITIVE',2.1)])
    split=receive(p,initial,0,[(0,'POSITIVE',.7)])
    split=receive(p,split,0,[(2,'POSITIVE',2.1)])
    split=receive(p,split,0,[(1,'POSITIVE',1.8)])
    np.testing.assert_allclose(split.mean,whole.mean,atol=2e-15,rtol=0.)
    np.testing.assert_allclose(split.covariance,whole.covariance,atol=2e-15,rtol=0.)
    assert abs(split.nll-whole.nll)<2e-15
    assert np.linalg.eigvalsh(whole.covariance).min()>-1e-14
    masked=receive(p,initial,0,[(0,'MISSING',None),(1,'ZERO',0.),(2,'INVALID',None)])
    np.testing.assert_array_equal(masked.mean,initial.mean);assert len(masked.seen)==3
    try:receive(p,masked,0,[(1,'POSITIVE',1.)])
    except ValueError as e:assert str(e)=='A_DUPLICATE_RV_RECEIPT'
    else:raise AssertionError('duplicate accepted')
    prior=posterior(p,whole);before=point_mean(p,*prior,steps=5).copy()
    poisoned=receive(p,whole,2,[(0,'POSITIVE',1.e7)])
    np.testing.assert_array_equal(before,point_mean(p,*posterior(p,whole),steps=5))
    assert not np.array_equal(poisoned.mean,whole.mean)
    try:advance(p,poisoned,1)
    except ValueError:pass
    else:raise AssertionError('past receipt accepted')
    batches=[(0,[(0,'POSITIVE',.7),(2,'POSITIVE',2.1)]),(3,[(1,'POSITIVE',1.8)])]
    result=evaluate(t,c,batches,tau=1.)
    scale=np.array([2.,3.,5.]);shifted=[(d,[(i,k,v*scale[i]) for i,k,v in marks]) for d,marks in batches]
    other=evaluate(t,c+np.log(scale),shifted,tau=1.)
    assert abs(other['J']-result['J']-sum(math.log(scale[i]) for _,marks in batches for i,_,_ in marks))<2e-14
    np.testing.assert_allclose(point_mean(other['parameters'],*posterior(other['parameters'],other['state']),steps=3),
        point_mean(p,*posterior(p,result['state']),steps=3)*scale,atol=3e-15,rtol=2e-15)
    null=null_embedding(t,3);a=evaluate(null,c,batches,tau=1.)
    hidden=null.copy();hidden[6]=.8;b=evaluate(hidden,c,batches,tau=1.)
    assert a['nll']==b['nll'];assert abs(b['J']-a['J']-.8**2/2)<2e-15
    np.testing.assert_array_equal(point_mean(a['parameters'],*posterior(a['parameters'],a['state']),steps=3),
        point_mean(b['parameters'],*posterior(b['parameters'],b['state']),steps=3))
    assert (a['parameters'].loading[:,0]==0).all()
    m,P=posterior(a['parameters'],a['state']);assert m[0]==0 and P[0,0]==1
    expected=np.exp(p.alpha+.5*np.sum(p.loading*p.loading*p.stationary,axis=1))
    np.testing.assert_allclose(point_mean(p,*posterior(p,initial),steps=7),expected,rtol=2e-15)
    t17,c17=fixture(17);s17=receive(decode(t17,c17),begin(decode(t17,c17),0),0,[(i,'POSITIVE',1.+i/10) for i in range(17)])
    assert math.isfinite(s17.nll)
    print('PASS: correlated partial batches, masks/duplicate keys, PSD, causal poison, units, null,17 names')


if __name__=='__main__':run()
