import numpy as np
import flow7
from driver7 import compare,check
from test_s3_310 import uniform,sample,data


def test_future():
    x=sample()
    d={k:np.concatenate((v,v,v)) for k,v in x.items()}
    d["row"][12:]=True
    d["fresh"][:]=True
    check(343,d,keys="ABCDEFGIJ",cuts=(12,254,390))


def ex(d,k,events=((12,(0,1,2)),),lag=(1,1)):
    r,m = np.zeros_like(d["k"]),np.zeros(len(d["row"]),bool)
    for t,names in events:
        m[t] = True
        r[t:] = False
        r[t:,list(names)] = True
    return compare(343,d,data(d),(r,m),k,lag)


def extended():
    d=uniform()
    return {k:np.concatenate([v,v]) for k,v in d.items()}


def setup_case():
    d=extended()
    d['hour_o'][253,0,0]=99.
    d['hour_c'][253,-1,0]=96.
    d['c'][253,0]=96.
    d['hour_c'][254,-1,0]=98.
    d['hour_c'][255,-1,0]=101.
    return d


def test_recover():
    d=setup_case()
    event=((250,[0]),)
    for k in 'ADG':
        x=ex(d,k,event)
        assert x['reasons'][254,0]==1
        assert x['reasons'][256,0]==(3 if k=='G' else 0)
    d['c'][190,0]=101.
    assert ex(d,'D',event)['reasons'][255,0]==3
    assert ex(d,'A',event)['reasons'][256,0]==3


def test_middle():
    d=setup_case()
    event=((250,[0]),)
    assert ex(d,'B',event)['reasons'][254,0]==1
    d['c'][211,0]=105.
    d['c'][232,0]=110.
    assert ex(d,'E',event)['reasons'][254,0]==0
    assert ex(d,'B',event)['reasons'][254,0]==1
    d['c'][248,0]=90.
    assert ex(d,'B',event)['reasons'][254,0]==0


def test_depth():
    d=setup_case()
    event=((250,[0]),)
    for k in 'CFJ':
        x=ex(d,k,event)
        assert x['reasons'][254,0]==1
        assert x['reasons'][255,0]==3
    d['hour_o'][253,0,0]=97.
    assert ex(d,'C',event)['reasons'][254,0]==0
    d['fresh'][1,0]=False
    assert ex(d,'F',event)['reasons'][254,0]==0
