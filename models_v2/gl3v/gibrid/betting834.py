"""K837 summable-prior capital recursion on a single receipt grid."""
import numpy as np
from scipy.special import logsumexp

LAMBDAS=np.linspace(0.,1.,9)
LOG_THRESHOLD=float(np.log(1800.))


def advance(log_s,n,m):
    if n<1 or log_s.shape!=(9,) or not np.isfinite(m) or m<0:
        raise ValueError('capital input')
    # (1-lambda)+lambda*m avoids cancellation near lambda=1,m=0.
    factor=(1-LAMBDAS)+LAMBDAS*m
    log_factor=np.full(9,-np.inf)
    np.log(factor,out=log_factor,where=factor>0)
    log_w=-np.log(float(n))-np.log(float(n+1))
    updated=log_factor+np.logaddexp(log_s,log_w)
    log_e=float(np.logaddexp(logsumexp(updated)-np.log(9.),-np.log(float(n+1))))
    assert np.isfinite(log_e)
    return updated,log_e


class Capital:
    """Only a valid settled receipt may perform an alarm check."""
    def __init__(self):
        self.log_s=np.full(9,-np.inf)
        self.n=0
        self.log_e=0.
        self.state='INITIAL'

    def step(self,status,m=None):
        if self.state in ('KILLED_RAW','CENSORED_AUDIT'):
            raise ValueError('absorbed or censored process cannot restart')
        if status=='VALID':
            if m is None:raise ValueError('valid receipt needs its group outcome')
            self.n+=1
            self.log_s,self.log_e=advance(self.log_s,self.n,m)
            self.state='ACTIVE'
            return dict(checked=True,log_e=self.log_e,alarm=self.log_e>=LOG_THRESHOLD)
        if m is not None:raise ValueError('an invalid or pending receipt cannot consume its outcome')
        if status=='KILLED_RAW':
            self.log_s[:]=-np.inf;self.log_e=-np.inf;self.state=status
        elif status=='CENSORED_AUDIT':
            self.state=status
        elif status=='PENDING':
            self.state=status
        else:raise ValueError('receipt status')
        return dict(checked=False,log_e=None,alarm=False)
