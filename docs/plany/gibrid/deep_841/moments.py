"""Descriptive H_perp score using original heldout M17, never a new loss mask."""
import numpy as np


def heldout(residual,defined,y,issued_l,weights,ok,projection_status):
    residual,defined,y,issued_l,weights,ok=map(np.asarray,(residual,defined,y,issued_l,weights,ok))
    if residual.shape!=y.shape+(30,) or defined.shape!=y.shape or defined.dtype!=bool:
        raise ValueError('841_DEEP_H_MOMENT_SCHEMA')
    at=defined&ok;mass=float(weights[ok].sum());coverage=float(weights[at].sum())
    if projection_status!='AVAILABLE' and defined.any():
        raise ValueError('841_DEEP_UNAVAILABLE_H_HAS_DEFINED_ROWS')
    result=dict(projection_status=projection_status,coverage_weight=coverage,
        unavailable_weight=mass-coverage,original_M17_weight=mass,
        defined_counts_by_name=at.sum(0),positive_counts_by_name=ok.sum(0),
        renormalized=False,loss_mask_changed=False,admission_gate=False)
    if not at.any():
        result.update(status='UNAVAILABLE_NO_DEFINED_HELDOUT_ROWS',moment=None)
        return result
    if not np.isfinite(residual[at]).all() or not np.isfinite(issued_l[at]).all() or (issued_l[at]<=0).any():
        raise ValueError('841_DEEP_H_DEFINED_FEATURE_OR_L_UNKNOWN')
    factor=weights[at]*(1.-y[at]/issued_l[at])
    value=np.einsum('ni,n->i',residual[at],factor,optimize=False)
    result.update(status='AVAILABLE',moment=value,coordinate_comparability='CUT_SPECIFIC_BASIS')
    return result
