import numpy as np
from book import Scenario
from series04.longbook import order
from series04.test_holds import example
from . import rules358 as actual
from . import dynamic


def queue(execute=actual.execute,release=actual.release,keys='ABCTUVX'):
    p,n=example()
    p.split=10
    n[:]=False
    n[120,0:3]=True
    p.close[121,1,1]=99.
    p.open[120,2,10]=101.
    p.close[124,3,1]=101.
    m=np.zeros_like(n)
    m[120:135:5,:5]=True
    m[134,5]=True
    src=order(p,np.where(m,-.1,np.nan),np.where(m,.01,np.nan),m,224)
    src.reference=p.raw=np.where(m,100.,np.nan)
    r=dynamic.build(p,src,np.where(m,10,2),n,execute,release,keys)
    return p,r


def test_dynamic_eligibility_and_expiry():
    p,r=queue()
    a,m=dynamic.run(p,'A',r['A'],Scenario())
    assert m['accepted'][5,0] and m['reason'][5,2]==5
    assert m['reason'][5,3]==3 and m['reason'][14,5]==2
    assert m['reason'][10,0]==3
    x=a[(a['day']==5)&(a['j']==0)][0]
    assert x['previous_at']==224 and x['known_at']==280 and x['prev_release']==4
    for k in 'TUV':
        b,q=dynamic.run(p,k,r[k],Scenario())
        assert q['reason'][5,0]==4 and q['reason'][5,2]==5
    b,q=dynamic.run(p,'C',r['C'],Scenario())
    assert q['reason'][5,1]==4
    p.present[125,1,8:11]=False
    b,q=dynamic.run(p,'C',r['C'],Scenario())
    assert q['reason'][5,1]==3
    b,q=dynamic.run(p,'B',r['B'],Scenario())
    assert q['reason'][5,3]==1
    old=a[0]['posted']
    p.open[124,0,8]=50.
    p.close[126:,0,:]=200.
    b,q=dynamic.run(p,'A',r['A'],Scenario())
    assert b[0]['posted']==old and b[0]['sold_at']==224
    assert b[(b['day']==5)&(b['j']==0)][0]['posted']<x['posted']
    b,q=dynamic.run(p,'A',r['A'],Scenario(delay=1))
    assert q['accepted'][5,2] and b[0]['buy']==11


def test359_why_cancelled():
    from . import rules359 as m
    for cause,allowed in [('guard','BC'),('no_open','C'),('filter','C'),('no_budget','AC'),('sub_lot','AC')]:
        p,r=queue(m.execute,m.release,m.KEYS)
        if cause=='no_open':
            p.present[120,2,10]=False
        if cause=='no_budget':
            p.lot[120,2]=0
        if cause=='sub_lot':
            p.lot[120,2]=100000
        if cause=='filter':
            for key,rule in r.items():
                rule.accept[120,2]=False
        for key in 'ABCTU':
            b,z=dynamic.run(p,key,r[key],Scenario())
            assert b[2]['status']==cause
            assert z['accepted'][5,2]==(key in allowed)
            assert z['accepted'][5,0]==(key!='U')
            initial=b[2].copy()
            p.open[126:,2,:]=99.
            y,w=dynamic.run(p,key,r[key],Scenario())
            assert y[2]==initial and w['reason'][5,2]==z['reason'][5,2]
    p,r=queue(m.execute,m.release,m.KEYS)
    b,z=dynamic.run(p,'B',r['B'],Scenario(delay=1))
    assert b[2]['q'] and b[2]['buy']==11 and b[2]['release']==4


def test371_decline_once_even_after_two_extensions():
    from . import rules371 as m
    p,r=queue(m.execute,m.release,m.KEYS)
    m.install(p,r['X'])
    x,z=dynamic.run(p,'A',r['A'],Scenario())
    assert z['accepted'][5,0] and z['accepted'][10,0]
    assert x[(x['day']==5)&(x['j']==0)][0]['effective']==0
    assert x[(x['day']==10)&(x['j']==0)][0]['q']
    c,z=dynamic.run(p,'C',r['C'],Scenario())
    assert not c[(c['day']==5)&(c['j']==0)][0]['q']
    p.shock[130,0]=-.11
    c,z=dynamic.run(p,'C',r['C'],Scenario())
    assert c[(c['day']==10)&(c['j']==0)][0]['q']
    v=np.zeros(4,dtype=x.dtype)
    v['day']=[0,9,18,27]
    v['q'][:2]=400
    v['sold_at'][:2]=[440,926]
    v['sell'][:2]=440
    m.prepare(p,'B',v[2],Scenario(),v[:2])
    m.prepare(p,'B',v[3],Scenario(),v[:3])
    assert not v[2]['effective'] and v[3]['effective'] and v[3]['streak']==2
