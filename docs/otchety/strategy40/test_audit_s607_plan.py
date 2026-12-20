from copy import deepcopy
import pytest
import audit_s607_plan as a


def test_sizes():
    data=dict(a.bounds())
    assert len(data)==548 and sum(data.values())==238173614
    assert data['review//support']==242
    assert all(data[f'E_{k}/primary/events']==2*31042 for k in a.RULES)


def fake():
    full=a.META+2**30
    rows=[dict(key=str(j),rows=1,logical=2**30,charge=a.META if j else full,sha='a'*64,
               full=full,clone=0 if j else None) for j in range(3)]
    extra=16*1024**2+288*1024
    return dict(role='author',entries=rows,files=3,logical=3*2**30,clones=2,service=16*1024**2,
                margin=288*1024,rows=3,reserved=full+2*a.META+extra,without_clone=3*full+extra)


@pytest.mark.parametrize('bad',[dict(clone=2),dict(sha='b'*64),dict(charge=0),dict(full=0),dict(rows=2)])
def test_bad_entry(bad):
    grid={str(n):1 for n in range(3)}
    data=fake()
    assert a.sizes('author',data,grid)['clones']==2
    data['entries'][1].update(deepcopy(bad))
    with pytest.raises(ValueError):
        a.sizes('author',data,grid)
