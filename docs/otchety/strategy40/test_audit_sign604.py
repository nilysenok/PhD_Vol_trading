import pytest
from audit_sign604 import D, GROUPS, exposure, reductions


def test_funding_effect():
    x=dict(gn=0,gi=1,b=1,dv=0,fee=1,net=1,rf=0,xs=1)
    y=dict(x,b=2,net=2,rf=2,xs=0)
    d=exposure(x,y)
    assert d['net']<0<d['xs']
    assert abs(d['net']-d['rf']-d['xs'])<D('1e-25')
    for k in ('gn','gi','b','dv','fee','rf','net','xs'):
        with pytest.raises(ValueError):
            exposure(dict(x,**{k:x[k]+1}),y)


def test_changes_with_unchanged_trade():
    items=[dict(group=g,n=0,net=0,K=0) for g in GROUPS]
    m={r['group']:r for r in items}
    m['common_rank'].update(n=1,K=-2)
    m['sale_rank'].update(n=1,net=-1,K=4)
    d=reductions(items,D(-1),D(2))
    assert sum(d.values())==3 and d['common_rank']==-2
    with pytest.raises(ValueError):
        reductions(items,D(-1),D(-1))
    with pytest.raises(ValueError):
        reductions(items[:-1],D(-1),D(2))
    m['common_rank']['net']=1
    with pytest.raises(ValueError):
        reductions(items,D(0),D(2))
