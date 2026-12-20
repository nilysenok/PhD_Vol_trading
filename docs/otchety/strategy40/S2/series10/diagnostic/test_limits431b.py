from series10.diagnostic.limits431b import explain


def test_minima():
    initial={'A':80,'B':85,'T':97}
    assert explain(100,initial,{'A':(51,9)})==dict(delta=5,before=['A'],after=['B'],sells={'A':51})
    assert explain(100,initial,{'B':(52,-8)})==dict(delta=-3,before=['A'],after=['B'],sells={'B':52})
    assert explain(100,initial,{'B':(52,1)}) is None
    assert explain(100,dict(A=80,B=80),{'A':(51,9)}) is None
    both=explain(100,dict(A=80,B=80),{'A':(51,21),'B':(52,24)})
    assert both==dict(delta=20,before=['A','B'],after=['cap'],sells={'A':51,'B':52})
    assert explain(100,dict(A=131,B=121),{'B':(51,-28)})['delta']==-7
