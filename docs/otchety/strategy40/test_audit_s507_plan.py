import pytest
from audit_s507_plan import limits, costs


def test_limits():
    data=limits()
    assert data['E_C2','requests']==62084 and data['Q','requests']==31042
    assert data['E_AJ','transitions']==124168 and data['E_REF','transitions']==62084


@pytest.mark.parametrize('size,billed',[(1,20480),(4096,20480),(4097,24576)])
def test_costs(size,billed):
    item=dict(size=size,charge=billed,sha='f'*64)
    assert costs([item]*288,4096)==288*billed+294912+2**24
    for bad in (dict(size=0),dict(sha='g'*64),dict(charge=billed-1)):
        with pytest.raises(ValueError):
            costs([item]*287+[dict(item,**bad)],4096)
