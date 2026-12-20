"""Synthetic observed-volume decisions."""
import numpy as np
from series04.test_holds import Scenario,example


def test_recent_volumes_never_use_current_or_future_trades():
    from .rules319 import filters
    p,x=example()
    p.volume[115:120,0,51]=200000.
    p.volume[115:120,0,8]=300000.
    for value in (0.,1.,1.e8,np.nan):
        p.volume[120:,0,:]=value
        a=filters(p)
        assert all(w[120,0] for w in a.values())
    p.present[110:120,0,8]=False
    a=filters(p)
    assert a['A'][120,0] and not a['B'][120,0] and a['C'][120,0]
    p.present[80:120,0,51]=False
    assert not any(w[120,0] for w in filters(p).values())
