"""Independent TRAIN backend tests on invented data, no production math imports."""
import numpy as np
import json
from pathlib import Path
from .gradient_reference import fixture,objective,gradient
from .train_filter import evaluate


def batches(logs,known,selected=None):
    days=range(len(logs)) if selected is None else selected
    return tuple((int(day),np.flatnonzero(known[day]),logs[day,known[day]]) for day in days)


def run():
    count=0;maximum=0.
    for n,days,seed in ((1,4,1921),(3,4,7821),(17,3,5247),(17,6,3812)):
        theta,c,logs,known=fixture(n,days,seed);selected=None
        if days==6:known[[1,3,4]]=False;selected=[0,2,5]
        elif n==3:known[1]=False
        result=evaluate(theta,c,batches(logs,known,selected),1.37)
        expected=gradient(theta,c,logs,known,1.37)
        np.testing.assert_allclose(result['J'],objective(theta,c,logs,known,1.37),atol=2e-11,rtol=2e-11)
        np.testing.assert_allclose(result['gradient'],expected,atol=2e-9,rtol=2e-9)
        maximum=max(maximum,float(max(abs(result['gradient']-expected))));count+=len(theta)
        units=np.linspace(-1.,1.,n)
        shifted=evaluate(theta,c+units,batches(logs+units,known,selected),1.37)
        np.testing.assert_allclose(shifted['gradient'],result['gradient'],atol=2e-9,rtol=2e-9)
    # Preserved FAKE endpoint with ill-conditioned R, not actual study data.
    from ..a_common_stress.exercise import fixture as fake_fixture
    root=Path(__file__).parent.parent/'a_common_stress'
    plan=json.loads((root/'PLAN.json').read_text());saved=json.loads((root/'output/RESULT.json').read_text())
    endpoint=saved['result']['diagonal'];c=np.array(saved['result']['location'])
    logs=np.log(fake_fixture(plan));known=np.ones_like(logs,bool)
    own=evaluate(np.array(endpoint['theta']),c,batches(logs,known),plan['tau_test_only'])
    np.testing.assert_allclose(own['J'],endpoint['J'],atol=2e-11,rtol=2e-11)
    np.testing.assert_allclose(own['gradient'],endpoint['gradient'],atol=2e-9,rtol=2e-9)
    return dict(passed=True,independent_original_coordinates=count,gradient_max_abs=maximum,
                ill_conditioned_FAKE_endpoint_verified=True,production_math_imports=0,actual_source_reads=0,optimizer_runs=0)


if __name__=='__main__':print(run())
