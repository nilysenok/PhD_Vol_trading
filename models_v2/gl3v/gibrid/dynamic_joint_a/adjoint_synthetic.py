"""Pure innovation-adjoint parity; failed-endpoint option reads FAKE data only."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .synthetic import fixture
from .gradient_data import prepare
from .gradient import evaluate as original
from .innovation_adjoint import evaluate


def compare(theta,c,data,tau):
    a,b=original(theta,c,data,tau),evaluate(theta,c,data,tau)
    np.testing.assert_allclose(a['J'],b['J'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(a['gradient'],b['gradient'],atol=2e-9,rtol=2e-9)
    np.testing.assert_allclose(a['mean'],b['mean'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(a['covariance'],b['covariance'],atol=2e-11,rtol=2e-11)
    return float(abs(a['gradient']-b['gradient']).max())


def run(failed=False):
    errors=[]
    for m in (1,3,17):
        t,c=fixture(m);data=prepare([(day,[(i,'POSITIVE',float(np.exp(.2*np.sin(day+i))))
            for i in range(m) if (day+i)%3]) for day in (0,2,5,7)],m)
        errors.append(compare(t,c,data,1.37))
    if failed:
        from docs.plany.gibrid.research_strategy_20261217.a_common_stress.exercise import fixture as stress
        root=Path(__file__).resolve().parents[4]/'docs/plany/gibrid/research_strategy_20261217/a_common_stress'
        plan=json.loads((root/'PLAN.json').read_text());result=json.loads((root/'output/RESULT.json').read_text())['result']
        y=stress(plan);data=prepare([(d,[(i,'POSITIVE',float(v)) for i,v in enumerate(row)]) for d,row in enumerate(y)],17)
        errors.append(compare(result['diagonal']['theta'],result['location'],data,plan['tau_test_only']))
        start=time.perf_counter();evaluate(result['diagonal']['theta'],result['location'],data,plan['tau_test_only'])
        print('FAILED_FAKE_ENDPOINT',errors[-1],'seconds',time.perf_counter()-start)
    print('PASS: innovationadjoint originalJ/allgradient/FILTER, max',max(errors))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--failed-endpoint',action='store_true');run(p.parse_args().failed_endpoint)
