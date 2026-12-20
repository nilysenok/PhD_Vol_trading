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
