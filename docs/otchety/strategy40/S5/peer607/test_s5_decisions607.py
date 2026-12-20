import pytest
from peer607 import decisions as d


def blank(n=0):
    return dict({x:'0' for x in d.COUNTS+d.LOGS+d.NONADDITIVE},n=str(n),dates='1',symbols='1',wait='-1.6')


def examples():
    t=dict(execution={},state={},time={})
    for path,part,session in d.timing():
        k=path,session,part
        q=blank(d.BASE[part])
        t['execution'][(*k,'a','b','c')]=dict(q)
        t['state'][(*k,'a')]=dict(q)
        t['time'][(*k,'c')]=dict(q)
    return t


def test_partition():
    assert len(d.checks(examples()))==74


@pytest.mark.parametrize('bad',[dict(allowed='1'),dict(gap='-1.1'),dict(symbols='2'),dict(wait='1.6'),
                                dict(fill_dates='-1'),dict(n='0'),dict(wait_n='0.5')])
def test_bad_row(bad):
    t=examples()
    next(iter(t['time'].values())).update(bad)
    with pytest.raises(AssertionError):
        d.checks(t)


def test_dates():
    v=blank(1)
    r=blank(2)
    r['wait']='-3.2'
    d.aggregate(r,[v,v])
    r['dates']='2'
    d.aggregate(r,[v,v])
    r['dates']='3'
    with pytest.raises(AssertionError):
        d.aggregate(r,[v,v])


def test_funnel():
    index={}
    for path in d.PATHS[1:]:
        for part,n in d.BASE.items():
            for i,k in enumerate(d.stages(path)):
                q={}
                for name,v in zip(d.AXES,(n,n//17,17)):
                    q[name]=str(0 if i else v)
                    q['base_'+name]=str(int(not i))
                    q['share_'+name]=q['base_'+name] if i<=1 else ''
                index[path,part,k]=q
    assert len(d.funnel(index))==548
    index['A','R1','ready']['share_n']='0'
    with pytest.raises(AssertionError):
        d.funnel(index)
