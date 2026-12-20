import pytest
from s506.place import GIB,RESERVED,SAFETY,cost,replay,run


@pytest.mark.parametrize('pending',[0,GIB])
@pytest.mark.parametrize('excess,deficit,status',[(0,0,'PASS'),(1,0,'ROLE'),(0,1,'VOLUME'),(1,1,'BOTH')])
def test_limits(pending,excess,deficit,status):
    physical=789
    remaining=456
    next_charge=123
    free=RESERVED+pending+SAFETY+remaining+physical-deficit
    estimate=GIB-next_charge-SAFETY-remaining+excess
    assert cost(free,100,estimate,remaining,next_charge,physical,pending)==status
    assert cost(free,estimate,100,remaining,next_charge,physical,pending)==status
    events=[[1,'INITIAL',free+100,0,0,0,0,0,0,0,'OBSERVE'],
            [2,'CHECK',free,100,100,estimate,1,remaining,next_charge,physical,status]]
    assert replay(events,pending,False)==(100,[] if status=='PASS' else [1])
    if status!='PASS':
        with pytest.raises(ValueError):
            replay(events,pending,True)
        with pytest.raises(ValueError):
            replay(events+[events[-1]],pending,False)
    else:
        replay(events,pending,True)


def test_changes_only_charge_falls():
    f=12*GIB
    values=[[1,'INITIAL',f,0,0,0,0,0,0,0,'OBSERVE'],
            [2,'CHECK',f-5,5,5,1,0,0,0,0,'PASS'],
            [3,'CHECK',f,0,5,1,0,0,0,0,'PASS'],
            [4,'CHECK',f-3,3,8,2,1,0,0,0,'PASS']]
    assert replay(values,GIB,True)==(8,[])
    for i,bad in [(0,2),(3,0),(4,3),(10,'STOP')]:
        copy=values[-1].copy()
        copy[i]=bad
        with pytest.raises(ValueError):
            replay(values[:-1]+[copy],GIB,True)
    with pytest.raises(ValueError):
        run('02')
