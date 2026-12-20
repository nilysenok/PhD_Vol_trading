"""Synthetic calendars, no stored inputs."""
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.mark.parametrize('day,expected',[(1,0),(2,116),(3,62),(4,0)])
def test_retry_keeps_end_and_avoids_sale_date(day,expected):
    from .rules258 import schedule
    a,b=[np.zeros((10,1),bool) for _ in range(2)]
    a[1,0]=True
    b[1+day,0]=True
    due=schedule(a,a,b)[:,0]
    assert due[1]==62 and due[1+day]==expected
    b[3:5]=True
    assert schedule(a,a,b)[:,0].tolist()==[0,62,0,116,0,0,0,0,0,0]
    assert schedule(a,~a,b)[1,0]==224
