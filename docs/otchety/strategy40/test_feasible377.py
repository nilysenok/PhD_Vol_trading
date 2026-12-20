import numpy as np
from audit_feasible377 import CAP, occupancy, measures, frontier, chunks


def test_trim_and_overlap():
    grid=np.ones((4,17,54),bool)
    grid[1,0,24:]=False
    fields='day j buy sell q bars debit trim_q trim_sell trim_bars'.split()
    b=np.zeros(1,[(k,'i8') for k in fields]+[('future_bars','i8',10)])
    for k,v in zip(fields,[0,0,50,112,4,4,CAP//17,2,60,6]):
        b[k]=v
    b['future_bars'][0,:2]=[24,4]
    exp,spans=occupancy([b],grid,grid.sum(2))
    np.testing.assert_allclose(exp*17,[4/54,.625,2/54,0])
    assert spans.tolist()==[[0,50,112,1,60]]


def test_split():
    assert chunks('B',96,{'first':1,'second':2},9)==[1,2]
    assert chunks('C',96,{'first':1,'second':2},9)==[9]
    assert chunks('A',167,{'A1':2,'B1':3,'A0':1},9)==[1,2]


def test_dd_and_activity():
    x=np.zeros((4,17),int)
    x[:3,:2]=[[10,-3],[-1,4],[1,-9]]
    out=measures(x,x!=0,np.zeros(4),np.zeros(4))
    assert out['drawdown_pct']==100*10/CAP
    assert abs(out['positive_pct']-100/17)<1e-12


def test_pareto_ties():
    def row(k,s,r,d):
        return dict(id=k,sharpe=s,annual_pct=r,drawdown_pct=d,positive_pct=54)
    assert frontier([row(1,1,1,1),row(2,2,2,1),row(3,3,3,2),row(4,2,2,1)])==[2,3,4]
