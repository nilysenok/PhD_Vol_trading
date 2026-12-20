from livecheck3 import market,check,data
from live3 import compare
import numpy as np
from rules171 import stream
from peer171 import flows
import cash70


def test_future():
    d = market()
    d['hour_div'][32,0,:] = 0.4
    check(171,d,cuts=(12,28,139))


def test_sale():
    d = market()
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_k'][:] = True
    d['hour_div'][14,0,0] = 10
    d['hour_o'][14,0,0] = 110
    r = np.zeros_like(d['fresh'])
    r[12:14,0] = r[16:,0] = True
    marks = np.isin(np.arange(len(r)),[12,14,16])
    x = compare(171,d,data(d),(r,marks),'B',(1,1))
    assert x['reasons'][16,0]==2
    t,g,u,v,c = stream(d,x['held'],x['fills'],0)
    assert np.isclose(g.sum(),np.log(1.1)) and np.isclose(v.sum(),np.log(120/110))
    detail = list(flows(d,0,0,x['held'],x['fills']))
    np.testing.assert_allclose(np.array(detail)[:,1:].T,[g,u,v,c])
    grid = data(d)
    cash = cash70.account(grid['o'],grid['c'],grid['div'],x['held'])
    assert np.isclose((cash['G']-cash['C']).sum()*3/17,(g+u+v-c).sum())
    assert compare(171,d,grid,(r,marks),'E',(1,1))['team'][16,0]


def test_retention():
    d = market()
    d['hour_c'][:] = d['hour_o'][:] = 100
    d['hour_k'][:] = True
    d['k'][:] = True
    r = np.zeros_like(d['fresh'])
    r[12:14,0] = r[14:,1] = True
    marks = np.isin(np.arange(len(r)),[12,14])
    d['hour_o'][13,0,0] = 90
    d['hour_c'][13,8,0] = 95
    for key in 'AC':
        assert compare(171,d,data(d),(r,marks),key,(1,1))['team'][14,0]
    d['hour_c'][13,8,0] = 101
    assert compare(171,d,data(d),(r,marks),'C',(1,1))['team'][14,1]


def test_reconcile():
    import payer171
    d = market()
    r = np.zeros_like(d['fresh'])
    r[12:30,:3] = r[30:44,5:7] = r[44:,:3] = True
    flags = np.isin(np.arange(len(r)),[12,30,44])
    for key in 'ABCDEF':
        payer171.reconcile(171,d,data(d),(r,flags),key,(1,1))
