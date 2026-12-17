"""Saved primary endpoints are diagnostic inputs ONLY, never optimizer starts."""
import numpy as np
from .train_filter import evaluate


def endpoints(primary,prefix,tau,gtol):
    if primary['prefix']['cut']!=prefix.cut or primary['prefix']['past_digest']!=prefix.past_digest:
        raise ValueError('independent source prefix differs from selected primary first cut')
    result=primary['result']
    n=len(prefix.location);dimension=4*n+1+n*(n+1)//2
    np.testing.assert_allclose(prefix.location,result['location'],atol=2e-15,rtol=2e-15)
    np.testing.assert_array_equal(prefix.counts,primary['prefix']['counts'])
    np.testing.assert_allclose(prefix.pi,primary['prefix']['pi'],atol=2e-15,rtol=2e-15)
    report={}
    for label in ('diagonal','full'):
        saved=result[label];theta=np.array(saved['theta'])
        own=evaluate(theta,prefix.location,prefix.batches,tau)
        np.testing.assert_allclose(own['J'],saved['J'],atol=2e-9,rtol=2e-9)
        np.testing.assert_allclose(own['gradient'],saved['gradient'],atol=2e-9,rtol=2e-9)
        free=np.r_[np.arange(n),np.arange(2*n+1,dimension)] if label=='diagonal' else np.arange(dimension)
        norm=float(max(abs(own['gradient'][free])))
        if not saved['passed'] or norm>gtol:raise ValueError('independent original endpoint criterion not met')
        report[label]=dict(original_J=own['J'],original_free_gradient_inf=norm,
                           gradient_max_abs=float(max(abs(own['gradient']-np.array(saved['gradient'])))))
    return dict(passed=True,endpoints=report,scope='FIXED_PRIMARY_THETA_ENDPOINT_AUDIT_NOT_TRAIN',
                optimizer_initialization_from_saved_primary=False)
