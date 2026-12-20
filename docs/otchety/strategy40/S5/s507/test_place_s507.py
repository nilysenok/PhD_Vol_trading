import pytest
from s507.place import GIB,RESERVED,SAFETY,cost,replay,run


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


from s507.place import verify_address,META,plan
from s507.forecast import bounds
from s507 import place
from s507.test_forecast_s507 import blank,example


def witness():
    fields=example()
    name='E_C'
    kind='trades'
    n=bounds(name,kind)
    spec=[name,kind,n,[row[:3] for row in fields]]
    changes=[[k,'double',t] for k,t,*_ in fields]
    proof=[name,kind,'a'*64,0,'b'*64,3,'positive_01',changes,'left','right']
    item=dict(name=name,kind=kind,rows=n,size=32769,sha='c'*64,charge=9*4096+META)
    return spec,proof,item,{'left':blank(True),'right':fields}


@pytest.mark.parametrize('bad',['rows','name','kind','sha','charge','substitutions','witness','ceiling',
                                'order','origin','empty','schema','overflow','role','unsupported'])
def test_synthetic_address(bad):
    spec,proof,item,schemas=witness()
    role='author'
    assert verify_address(role,spec,proof,item,schemas)==6
    if bad in item:
        item[bad]=42 if bad in ('rows','charge') else '000'
    elif bad=='substitutions':
        proof[7].pop()
    elif bad=='witness':
        spec[3][0][2]=False
    elif bad=='ceiling':
        spec[2]=item['rows']=31042
    elif bad=='order':
        schemas['left'].reverse()
    elif bad=='origin':
        proof[6]='matrix_01'
    elif bad=='empty':
        proof[5]=0
    elif bad=='schema':
        proof[9]='unknown'
    elif bad=='overflow':
        proof[5]=spec[2]+1
    elif bad=='role':
        role='independent'
    elif bad=='unsupported':
        spec[1]=proof[1]=item['kind']='../trades'
    else:
        pytest.fail('uncovered case')
    with pytest.raises(ValueError):
        verify_address(role,spec,proof,item,schemas)


def test_refuse_before_parse(monkeypatch):
    monkeypatch.setattr(place,'checked_bytes',lambda f:b'changed')
    monkeypatch.setattr(place,'parse_entry',lambda v:pytest.fail('early parsing'))
    with pytest.raises(ValueError,match='estimate SHA'):
        plan()
