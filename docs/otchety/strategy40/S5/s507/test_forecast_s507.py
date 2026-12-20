from copy import deepcopy
import pytest
from s507.forecast import choose,run,TYPES,bounds,R,NAMES,generator,footer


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


import numpy as np
import json
from types import SimpleNamespace
import pandas as pd
from s507 import forecast

def test_nominal_counts():
    assert R==31042
    for name in NAMES:
        size=62084 if name.startswith('E_') and name!='E_REF' else R
        for key in ('requests','trades','cash','best5_ranking'):
            assert bounds(name,key)==size
        assert bounds(name,'transitions')==bounds(name,'ledger')==2*size


def test_generator_without_projection(monkeypatch):
    monkeypatch.setattr(forecast,'original',lambda:SimpleNamespace(market=None,column=None))
    g=generator()
    for k in ('full_chain','kind','result'):
        a=g.column(k,'string',70,2,'requests')
        assert len(a)==70 and np.array_equal(a,g.column(k,'string',70,2,'requests'))
        if k=='kind':
            assert set(a)=={'DAY','NIGHT'}
        if k=='full_chain':
            assert all(len(bytes.fromhex(t))==32 for t in a)
    a=g.column('facts','string',3,456,'context')
    assert list(a)==list(g.column('facts','string',3,456,'context'))
    assert len(set(a))==3
    for data in a:
        doc=json.loads(data)
        assert [len(row[0]) for row in doc[4]]==[5,23,5,23]
        assert len(doc[9])==60 and len(doc[12])==len(doc[13])==9
        assert all(len(t)==10 and len(t[8])==60 for t in doc[13])
        assert len(doc[15])==12 and len(doc)==16
    with pytest.raises(ValueError):
        g.column('facts','double',1,456,'context')
    n,f=footer(pd.DataFrame(dict(facts=a)).to_parquet(index=False))
    assert n==3 and f[0][:3]==['facts','string',True]


def test_scope(monkeypatch):
    monkeypatch.setattr(forecast,'checked_bytes',lambda f:b'bad')
    monkeypatch.setattr(forecast,'inspect',lambda *a:pytest.fail('early inspection'))
    with pytest.raises(ValueError):
        run('02')
    for pair in ('cash_01','R_01','positive_02','matrix_01','positive_01'):
        with pytest.raises(ValueError):
            forecast.scan(pair,'author',{})
