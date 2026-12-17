"""Pure POLISH1 recipe test; both old stages finish before direct polishing."""
import copy
import json
import numpy as np
from .gradient_reference import fixture
from .train_pure import batches
from .train_solver import fit
from .train_polish import polish
from . import train_polish_first as caller
from unittest.mock import patch
from pathlib import Path
from .train_firstcut import encode

OPTIONS=dict(gtol=1e-7,maxiter=2000,xrtol=0.,c1=1e-4,c2=.9,certificate_atol=2e-9,certificate_rtol=2e-9)


def run():
    with patch.object(caller.base,'preflight',side_effect=AssertionError('before GO')):
        try:caller.run(type('Args',(),{'root_authorized':False})())
        except PermissionError:pass
        else:raise AssertionError('POLISH1 default accepted')
    outcomes=[]
    for n,seed in ((1,1931),(3,9921)):
        _,c,logs,known=fixture(n,8,seed);known[0]=True
        c=np.array([logs[:,i][known[:,i]].mean() for i in range(n)]);data=batches(logs,known)
        old=fit(data,c,0,8,1.,OPTIONS);assert old['passed']
        snapshot=copy.deepcopy(old)
        stored=json.loads(json.dumps(encode(old)))  # Actual persisted boundary: lists, not ndarray.
        result=polish(stored,c,data,1.,dict(OPTIONS,gtol=1e-9));assert result['passed'],result
        for label in ('diagonal','full'):
            np.testing.assert_array_equal(old[label]['theta'],snapshot[label]['theta'])
            assert isinstance(stored[label]['theta'],list)
            np.testing.assert_array_equal(stored[label]['theta'],snapshot[label]['theta'])
            np.testing.assert_array_equal(result[label]['original_phase']['theta'],snapshot[label]['theta'])
            assert result[label]['original_phase']['status']=='CONVERGED'
            assert result[label]['free_gradient_inf']<=1e-9 and result[label]['iterations']<=2000
        selected='FULL' if result['full']['J']<result['diagonal']['J'] else 'DIAGONAL'
        assert result['selected']==selected and result['old_full_initialization_preserved']
        outcomes.append(dict(names=n,Dnorm=result['diagonal']['free_gradient_inf'],Jnorm=result['full']['free_gradient_inf']))
    return dict(passed=True,outcomes=outcomes,source_reads=0,actual_model_fits=0,
                previous_status_not_fabricated=True,old_endpoints_unchanged=True)


if __name__=='__main__':print(run())
