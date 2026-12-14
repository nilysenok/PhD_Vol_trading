import pandas as pd
import pytest
from decimal import Decimal as D,localcontext
from model import QUERY,PREC,RULES,KEYS,predict,moments,fit_edges,same,N,O
from test_r5 import panel,NAMES
TAU=pd.Timestamp('2018-04-01')


def inputs():
    p=panel()
    p['tp']=p.date+pd.Timedelta(days=22)
    return p,p.loc[p.date.dt.quarter==2,QUERY]


def test_empty():
    h,q=inputs()
    p,log=predict(h.iloc[:0],q,TAU,NAMES)
    assert not log['edges'] and not log['groups']
    assert all(c['b']==1 for c in log['cells'])
    assert (p.raw_A==p.clip_A).all()


def test_unbalanced():
    h,q=inputs()
    h=h[h.ticker!=NAMES[0]]
    p,log=predict(h,q,TAU,NAMES)
    assert not log['edges']
    assert all(c['missing']==NAMES[0] for c in log['groups'])
    assert (p.raw_A==p.raw_V).all() and (p.raw_B==p.raw_C).all()
    assert (p.loc[p.ticker==NAMES[0],'raw_I']==p.loc[p.ticker==NAMES[0],'raw_V']).all()


def test_equal():
    h,q=inputs()
    h['rv']=h['F']=h['G']=1.
    q=q.assign(F=1.,G=1.)
    p,log=predict(h,q,TAU,NAMES)
    assert all(c['b']==1 for c in log['cells'])
    assert p.filter(regex='^raw_|^clip_').eq(1).all(axis=None)


def test_moments():
    with localcontext() as ctx:
        ctx.prec=PREC
        z=[[D(2),O]+[O]*15,[O,D(2)]+[D(3)]*15]
        e=moments(z)
        assert e['A'][0,1][3]==e['B'][0,1][3]
        assert e['A'][0,1][3]>e['C'][0,1][3]
        same(e['B'][0,2][3],D(3)/7)
        y=[[D('1e200')]+[O]*16,[O]*17]
        f=moments(y)
        same(f['A'][0,1][3],f['C'][0,1][3])
        assert f['B'][0,1][3]>f['C'][0,1][3]
        assert all(fit_edges(t)[1]['err']<=D('1e-65') for t in f.values())


def test_market():
    h,q=inputs()
    _,l=predict(h,q,TAU,NAMES)
    h.loc[h.date==h.date.min(),'rv']*=16
    _,m=predict(h,q,TAU,NAMES)
    both=list(zip(l['cells'],m['cells']))
    assert any(x['b']!=y['b'] for x,y in both if x['rule']=='V')
    for x,y in both:
        if x['rule']=='A':
            same(x['theta'],y['theta'])
    for k in 'BC':
        assert any(abs(x['theta']-y['theta'])>D('1e-8') for x,y in both if x['rule']==k)


def test_permutation():
    h,q=inputs()
    _,l=predict(h,q,TAU,NAMES[::-1])
    swap=dict(zip(NAMES,NAMES[::-1]))
    _,m=predict(h.replace({'ticker':swap}),q.replace({'ticker':swap}),TAU,NAMES)
    b={(c['anchor'],c['ticker'],c['rule']):c['b'] for c in l['cells']}
    for c in m['cells']:
        if not c['rule'].startswith('X'):
            same(c['b'],b[c['anchor'],swap[c['ticker']],c['rule']])
    for a,i,r in b:
        if r.startswith('X'):
            assert b[a,i,r]==b[a,NAMES[(NAMES.index(i)+int(r[1:]))%17],'A']


def test_future():
    h,q=inputs()
    h.loc[h.date==h.loc[h.tp<TAU,'date'].max(),'tp']=TAU
    p,l=predict(h,q,TAU,NAMES)
    h.loc[h.tp>=TAU,['rv','f1','g1','f5','g5','F','G']]=float('nan')
    for hist in (h,h[h.tp<TAU]):
        x,m=predict(hist,q,TAU,NAMES)
        pd.testing.assert_frame_equal(x,p,check_exact=True)
        assert l==m


def test_bad():
    h,q=inputs()
    for bad in (q.assign(f1=.1),q.assign(tp=TAU),q.assign(rv=1.),q.assign(F=0.),
                pd.concat([q,q]),q.assign(date=TAU-pd.Timedelta(days=1))):
        with pytest.raises(ValueError):
            predict(h,bad,TAU,NAMES)
    for bad in (h.assign(tp=h.date),h.assign(rv=0.),pd.concat([h,h])):
        with pytest.raises(ValueError):
            predict(bad,q,TAU,NAMES)


def test_common_target_distinct_origins():
    h,q=inputs()
    h.loc[h.ticker==NAMES[0],'date']-=pd.Timedelta(days=1)
    n=h.loc[h.tp<TAU,'tp'].nunique()
    p,log=predict(h,q,TAU,NAMES)
    assert all(c['T']==n for c in log['convergence'])
    q1=q[q.date==q.date.min()]
    x,partial=predict(h,q1,TAU,NAMES)
    assert log==partial
    pd.testing.assert_frame_equal(x,p[p.date==q.date.min()].reset_index(drop=True),check_exact=True)


def test_dual_anchor():
    h,q=inputs()
    a,l=predict(h,q,TAU,NAMES)
    swap={'F':'G','G':'F'}
    b,r=predict(h.rename(columns=swap),q.rename(columns=swap)[QUERY],TAU,NAMES)
    for k,j in [('K14','K11'),('K11','K14')]:
        cols=['raw_'+x for x in RULES]+['clip_'+x for x in RULES]
        pd.testing.assert_frame_equal(a.loc[a.anchor==k,cols].reset_index(drop=True),
                                      b.loc[b.anchor==j,cols].reset_index(drop=True),check_exact=True)
