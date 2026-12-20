"""An external check of the per-table measurements on an invented volume."""
from base64 import b64encode
from struct import pack
from zlib import compress

import pytest

from audit_s605_load import LIMIT, trace


def fixture():
    # One table. A release must not reimburse an earlier write.
    raw=b''.join(pack('>hq',idx,change) for idx,change in [(-1,5),(0,0),(0,-7),(0,10),(-2,1)])
    start=LIMIT*5
    readings=[
        dict(step=-1,probe=0,change=5,before=start,after=start-5,observed=5),
        dict(step=0,probe=1,change=0,before=start-5,after=start-5,observed=5),
        dict(step=0,probe=2,change=-7,before=start-5,after=start+2,observed=5),
        dict(step=0,probe=3,change=10,before=start+2,after=start-8,observed=15),
        dict(step=-2,probe=4,change=1,before=start-8,after=start-9,observed=16)]
    return dict(initial=start,last=start-9,pending=3*LIMIT,observed=16,
                trace=dict(encoded=b64encode(compress(raw)),increases=7,count=5,
                           largest=[readings[i] for i in [3,0,4,1,2]]))


def test_release_is_separate():
    assert trace(fixture(),1)==dict(measurements=5,freed=7,observed=16,peak=10,peak_step=0)


@pytest.mark.parametrize('bad',[{'last':LIMIT},{'observed':9},{'pending':4*LIMIT}])
def test_bad_total(bad):
    with pytest.raises(ValueError):
        trace({**fixture(),**bad},1)


def test_wrong_measurement():
    seal=fixture()
    seal['trace']['largest'][0]['change']+=1
    with pytest.raises(ValueError):
        trace(seal,1)
    with pytest.raises(ValueError):
        trace(fixture(),2)
