from .rules412 import state


def test412_clock():
    x=[dict(day=0,buy=13,sell=224,release=4,q=20)]
    assert state(x,0,0,10,13)==(False,-1,False,0)
    assert state(x,0,0,13,13)==(False,-1,False,13)
    assert state(x,0,0,14,13)==(True,-1,False,13)
    assert state(x,4,0,8,0)==(True,-1,True,0)
    assert state(x,4,0,9,0)==(False,224,True,0)
    x.append(dict(day=6,buy=14,sell=-1,release=10,q=0))
    assert state(x,5,0,16,19)==(False,224,False,0)
    assert state(x,6,0,16,13)==(False,224,False,13)
    x[1].update(q=2,sell=230)
    assert state(x,5,0,16,19)==(False,224,False,0)
    assert state(x,6,0,14,13)==(False,224,False,13)
    assert state(x,6,0,15,13)==(True,-1,False,13)


def test414_after_actual_open():
    from .rules414 import setback,deadline
    from series04.test_holds import example
    import numpy as np
    p,m=example()
    p.origin_price=np.full_like(m,101.,dtype=float)
    p.moves={13:m,16:m.copy()}
    assert setback(p,120,0,10)==16
    assert setback(p,120,0,13)==-1
    assert deadline(p,'A',120,0,10,-1)==224
    assert deadline(p,'B',120,0,10,-1)==440
    assert deadline(p,'C',120,0,10,-1)==440
    p.close[124,0,4]=101.
    assert deadline(p,'C',120,0,10,-1)==278
    p.close[121,0,5]=101.
    assert deadline(p,'C',120,0,10,-1)==224
    assert deadline(p,'B',120,0,10,123)==224
