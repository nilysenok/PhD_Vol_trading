import pytest
import numpy as np
from s506.forecast import replace_empty,bounds,limit,NAMES,R,generator


def pair():
    return (dict(rows=0,columns=[['key','string',True],['result','null',True]]),
            dict(rows=2,columns=[['key','string',True],['result','double',True]]))


def test_attribute_source():
    a,b=pair()
    out,changes=replace_empty(a,b)
    assert changes==[['result','null','double']] and out==b['columns']
    assert a['columns'][1][1]=='null'
    assert replace_empty(b,a)==(out,[])


@pytest.mark.parametrize('bad',['empty','present','null','type','flag','order','key','extra'])
def test_unqualified_schema(bad):
    a,b=pair()
    if bad=='empty':
        b['rows']=0
    if bad=='present':
        a['rows']=2
    if bad=='null':
        b['columns'][1][1]='null'
    if bad=='type':
        b['columns'][0][1]='double'
    if bad=='flag':
        b['columns'][0][2]=False
    if bad=='order':
        b['columns'].reverse()
    if bad=='key':
        b['columns'][0][0]='different'
    if bad=='extra':
        b['columns'].append(['added','string',True])
    with pytest.raises(ValueError):
        replace_empty(a,b)


def test_nominal_counts():
    assert R==31042
    for name in NAMES:
        size=62084 if name.startswith('E_') and name!='E_REF' else R
        for key in ('requests','trades','cash','best5_ranking'):
            assert bounds(name,key)==size
        assert bounds(name,'transitions')==bounds(name,'ledger')==2*size


def test_generator_without_projection():
    g=generator()
    for k in ('full_chain','kind','result'):
        a=g.column(k,'string',70,2,'requests')
        assert len(a)==70 and np.array_equal(a,g.column(k,'string',70,2,'requests'))
        if k=='kind':
            assert set(a)=={'DAY','NIGHT'}
        if k=='full_chain':
            assert all(len(bytes.fromhex(t))==32 for t in a)
    assert g.column('missing','int64',200,3,'context').max()<1024
