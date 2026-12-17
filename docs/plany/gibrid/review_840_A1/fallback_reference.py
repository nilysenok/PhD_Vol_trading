"""Independent A1v2 cut-causal mode decision. No readers or responses."""
import numpy as np


def mode(active_count,rank):
    if active_count<9:return 'COLD'
    if not np.isfinite(rank['reference']) or rank['reference']<=0:
        raise ArithmeticError('INVALID_ANCHORED_SCALE')
    return 'FULL' if list(rank['ranks'])==[1,1] else 'C_ONLY'


def issue_c_only(c_output,c_raw):
    """The only fitted model is C; no invented H/S optimizer certificate."""
    return np.repeat(np.asarray(c_output)[None,:],4,axis=0),np.repeat(np.asarray(c_raw)[None,:],4,axis=0)
