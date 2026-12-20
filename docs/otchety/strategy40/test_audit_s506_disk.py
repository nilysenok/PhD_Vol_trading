import pytest
from audit_s506_disk import expected, meters, signature, FIELDS, GIB, MIB, META, HOLD, SLOT


def trial():
    items=[{'size':10,'charge':META+4096}]
    initial=HOLD+3*GIB
    begin={'role':'author','pending':GIB,'free':initial}
    rows=[]
    for i,(est,logical,remaining,cost) in enumerate(expected(items)):
        free=initial-4096 if i==3 else initial
        rows.append([i,'CHECK' if i else 'INITIAL',free,4096 if i==3 else 0,
                     4096 if i>=3 else 0,est,logical,remaining,cost,cost,'PASS' if i else 'OBSERVE'])
    end=dict(fields=FIELDS,readings=rows,meter_sha=signature(rows),role='author',initial=initial,
             estimate=est,measured=4096,charged=est,logical=SLOT+10,remaining=8*MIB,free=initial)
    return begin,end,items,'author'


def test_debits_and_release():
    args=trial()
    assert len(args[1]['readings'])==8
    assert meters(*args)>0
    assert len(list(expected(args[2]*288)))==869


@pytest.mark.parametrize('i,j,value',[(4,4,0),(1,8,0),(2,6,0),(3,7,0),(5,9,0),(6,5,0),(7,10,'ROLE')])
def test_bad_trace_with_rebuilt_digest(i,j,value):
    args=trial()
    end=args[1]
    end['readings'][i][j]=value
    end['meter_sha']=signature(end['readings'])
    with pytest.raises(ValueError):
        meters(*args)


def test_under_reserved():
    args=trial()
    args[0]['pending']=0
    with pytest.raises(ValueError):
        meters(*args)


def test_free_space_boundary():
    for change in (0,-1):
        args=trial()
        end=args[1]
        # At step 3 the volume has fallen by one block, before the next write.
        free=HOLD+GIB+end['estimate']+8*MIB+4096+change
        end['initial']=end['free']=free
        for row in end['readings']:
            row[2]=free-(4096 if row[0]==3 else 0)
        end['meter_sha']=signature(end['readings'])
        if change:
            with pytest.raises(ValueError,match='quota'):
                meters(*args)
        else:
            assert meters(*args)>0
