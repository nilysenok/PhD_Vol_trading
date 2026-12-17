"""Synthetic optimizer runs only; these do not consume historical trial counters."""
import numpy as np
from .gradient_data import prepare
from .optimizer import solve
from .optimizer_start import spectral

OPTIONS=dict(gtol=1e-5,maxiter=150,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-10,certificate_rtol=2e-10)


def run():
    for m in (1,3):
        batches=[(t,[(i,'POSITIVE',float(np.exp(.15*np.sin(t+i)))) for i in range(m)]) for t in range(12)]
        data=prepare(batches,m);result=solve(data,domain_start=0,cut=12,tau=.5,options=dict(OPTIONS))
        assert result['passed'],result
        assert result['optimizer_runs']==2 and result['selected_J']<=result['diagonal']['J']
        if m==1:assert result['selected']=='DIAGONAL'
        print('SYNTHETIC',m,result['selected'],result['diagonal']['iterations'],result['full']['iterations'])
        cap=solve(data,0,12,tau=.5,options=dict(OPTIONS,maxiter=0))
        assert cap['status']=='DIAGONAL_FAILED' and cap['diagonal']['status']=='MAXITER'
        poison=prepare(batches+[(12,[(0,'POSITIVE',1e30)])],m)
        try:solve(poison,0,12,tau=.5,options=dict(OPTIONS))
        except ValueError as e:assert str(e)=='A_FUTURE_OR_OUTSIDE_DOMAIN_BATCH'
        else:raise AssertionError('future batch admitted')
    block=np.array([[0.,1.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.],[0.,0.,1.,0.]])
    rho,b=spectral(block);assert rho==1.;np.testing.assert_allclose(b,[2**-.5,2**-.5,0.,0.],atol=2e-15)
    data=prepare([(t,[(i,'POSITIVE',float(np.exp(.05*np.sin(t+i)))) for i in range(17)]) for t in range(4)],17)
    short=solve(data,0,4,tau=.5,options=dict(OPTIONS,maxiter=1))
    assert short['status']=='DIAGONAL_FAILED' and short['optimizer_runs']==1
    print('PASS: synthetic BFGS/certificates, tieD/spectralties, maxiter,17namecap, futureSTOP')


if __name__=='__main__':run()
