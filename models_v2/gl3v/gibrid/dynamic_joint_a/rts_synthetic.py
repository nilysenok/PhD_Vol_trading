"""Invented RTS/Fisher parity and optional timing; no historical fit or IO."""
import argparse
import time
import numpy as np
from .synthetic import fixture
from .parameters import null_embedding
from .gradient_data import prepare
from .gradient import evaluate as forward
from .rts_gradient import evaluate as fisher


def batches(m,days):
    return [(t,[(i,'POSITIVE',float(np.exp(.2*np.sin(t*.1+i)))) for i in range(m) if (t+i)%7]) for t in range(days)]


def run(profile=False):
    errors=[]
    for m in (1,3,17):
        theta,c=fixture(m);data=prepare(batches(m,7),m)
        for t in (theta,null_embedding(theta,m)):
            a,b=forward(t,c,data,tau=1.37),fisher(t,c,data,tau=1.37)
            np.testing.assert_allclose(a['J'],b['J'],rtol=0.,atol=2e-12)
            np.testing.assert_allclose(a['gradient'],b['gradient'],rtol=2e-10,atol=2e-10)
            np.testing.assert_allclose(a['mean'],b['mean'],rtol=0.,atol=2e-15)
            np.testing.assert_allclose(a['covariance'],b['covariance'],rtol=0.,atol=2e-15)
            errors.append(float(abs(a['gradient']-b['gradient']).max()))
    t,c=fixture(3);empty=prepare([(0,[(i,'MISSING',None) for i in range(3)]),(7,[])],3)
    a=fisher(t,c,empty,tau=1.37);np.testing.assert_array_equal(a['gradient'],t/1.37**2)
    print('PASS: RTS/Fisher vs frozen forward allcoords/null/masks/finalFILTER; max',max(errors))
    if profile:
        t,c=fixture(17)
        for days in (100,1000):
            data=prepare(batches(17,days),17);times={};outputs={}
            for name,method in [('forward',forward),('fisher',fisher)]:
                start=time.perf_counter();outputs[name]=method(t,c,data,tau=1.37);times[name]=time.perf_counter()-start
            np.testing.assert_allclose(outputs['forward']['gradient'],outputs['fisher']['gradient'],rtol=2e-9,atol=2e-9)
            print('PROFILE',days,times,'speedup',times['forward']/times['fisher'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profile',action='store_true');run(p.parse_args().profile)
