"""Synthetic counterexample: exact profile optimum can miss ordinary mean."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def main():
    r=np.array([[3.,1.],[.25,.75]])
    mean=r.mean(axis=1);profile=r/mean[:,None]
    def prof(b):
        return np.mean(2*(logsumexp(np.log(r)-b,axis=1)-np.log(r.sum(axis=1)))+sum(b))
    def ordinary(b):return np.mean(np.sum(r*np.exp(-b)+b,axis=1))
    p=minimize(prof,np.zeros(2),method='BFGS',tol=1e-10)
    exact=np.log(r.mean(axis=0))
    assert abs(p.fun)<1e-12
    assert prof(exact)>1e-3
    assert ordinary(exact)<ordinary(np.zeros(2))
    covariance=np.mean((mean-mean.mean())[:,None]*(profile-profile.mean(axis=0)),axis=0)
    np.testing.assert_allclose(r.mean(axis=0),mean.mean()*profile.mean(axis=0)+covariance)
    result=dict(profile_optimum=p.fun,ordinary_gain=float(ordinary(np.zeros(2))-ordinary(exact)),
                lost_covariance=covariance.tolist(),ordinary_forecast=np.exp(exact).tolist())
    Path(__file__).with_name('target_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
