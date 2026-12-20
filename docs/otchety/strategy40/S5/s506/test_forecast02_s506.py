from copy import deepcopy
import pytest
from s506.forecast02 import choose,run,TYPES,EMPTY_M,EMPTY_P


def example():
    return [[name,dtype,True,'INT64' if dtype!='string' else 'BYTE_ARRAY',
             'String' if dtype=='string' else 'None','NONE','unit','unit']
            for name,dtype in TYPES.items()]


def blank(as_number):
    empty=example()
    for x in empty:
        x[1],x[3],x[4]=('double','DOUBLE','None') if as_number else ('null','INT32','Null')
    return empty


@pytest.mark.parametrize('role',['author','independent'])
@pytest.mark.parametrize('empty',[0,1])
def test_one_complete_schema(role,empty):
    p=example()
    cols=[p,p]
    cols[empty]=blank(role=='author')
    before=deepcopy(cols)
    q,diff=choose(role,'E_REF/trades',(empty,1-empty),*cols)
    assert q==[x[:3] for x in p] and cols==before and len(diff)==6
    assert {q[0] for q in diff}==set(TYPES)
    assert choose(role,'A/trades',(2,1),p,p)==(q,[])


@pytest.mark.parametrize('problem',['missing','both','swap','nullability','physical','logic','type',
                                    'untagged','independent','untyped','extra','elsewhere','double'])
def test_stop(problem):
    p=example()
    m=blank(True)
    key='REF118/trades'
    lengths=(0,1)
    if problem=='missing':
        m.pop()
    elif problem=='both':
        lengths=(0,0)
    elif problem=='swap':
        p.reverse()
    elif problem=='nullability':
        m[0][2]=False
    elif problem in ('physical','logic','type'):
        m=deepcopy(p)
        lengths=(1,3)
        m[0][{'physical':3,'logic':4,'type':1}[problem]]='wrong'
    elif problem=='untyped':
        p=blank(False)
    elif problem=='untagged':
        m=blank(False)
    elif problem=='double':
        p[0][1]='int64'
    elif problem=='extra':
        m.append(list(m[0]))
        p.append(list(p[0]))
    elif problem=='elsewhere':
        key='REF118/positions'
    with pytest.raises(ValueError):
        choose('independent' if problem=='independent' else 'author',key,lengths,m,p)


def test_scope():
    assert len(EMPTY_M)==17 and len(EMPTY_P)==60 and len(EMPTY_M|EMPTY_P)==77
    with pytest.raises(ValueError):
        run('01')
