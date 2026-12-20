"""Audit the entire executable sale window separately from the permission to extend."""
from statistics import median
import numpy as np
from .verify_horizon import verify


def window(p,sig,choose):
    partial=dict(sig)
    for k in 'ABCTU':
        assert np.all(sig[k+'anchor']==478)
        partial[k+'anchor']=np.full_like(sig[k+'anchor'],440)
    def decision(p,k,i,j,lag,o,q,cost,cfg):
        if lag is not None:
            return 224
        if k=='U':
            return 440
        return choose(p,k,i,j,q,cfg)
    return verify(p,partial,decision,True)


def verify372(p,sig):
    def choose(p,k,i,j,q,cfg):
        def previous(slot):
            x=p.high if cfg.upper else p.low
            values=[p.volume[t,j,slot]*(x[t,j,slot] if k=='A' else 1)
                    for t in range(i-36,i+4) if np.isfinite(p.close[t,j,-1]+p.volume[t,j,slot])]
            return median(values[-20:]) if len(values)>=20 else None
        main=previous(8)
        if k=='A':
            early=previous(2+cfg.delay)
            if early is not None and (main is None or main<early):
                return 434
        else:
            other=previous(46+cfg.delay)
            if main is not None and other is not None and 100*q>main*cfg.participation:
                if k=='B' and other>main:
                    return 478
                if k=='C' and 100*q>other*cfg.participation:
                    return 424
        return 440
    return window(p,sig,choose)
