"""Constructed cases with distinct first and 10:00 openings."""
import pytest
import math
from check506 import Check
from prices03 import movement


def example(o):
    x=100.
    q=99.5
    prices=dict(gap=(o,101),pre_open=(x,o),first=(99,x),hour=(q,99),to_six=(q,o),
                wait_break=(102,q),confirm=(103,102),to_twelve=(103,o),queue=(102,103),before=(102,101))
    return {k:math.log(num/den) for k,(num,den) in prices.items()}


@pytest.mark.parametrize("o",[98.,100.,102.])
@pytest.mark.parametrize("group",["shapes","path"])
def test_opening(o,group):
    a=example(o)
    ix,v=("_mass","") if group=="shapes" else ("_n","_sum")
    r={k+ix:4 for k in a}
    r.update({k+v:x*(4 if v else 1) for k,x in a.items()})
    near=Check()
    movement(r,near,group)
    assert near.n==(3 if not v else 1)
    for target in (("pre_open","to_six","to_twelve","before","gap") if not v else ("pre_open","first","before","gap")):
        with pytest.raises(ValueError):
            movement({**r,target+v:r[target+v]+.001},Check(),group)
    movement({**r,"first"+ix:0,"first"+v:None},near,group)
    assert near.n==(5 if not v else 1)
