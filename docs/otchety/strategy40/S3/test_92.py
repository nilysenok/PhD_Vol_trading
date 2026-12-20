import numpy as np
from resize92 import features,resize


def test_cut_and_restore():
    p = 100+np.random.default_rng(42).normal(size=(180,17))
    live = np.ones_like(p,bool)
    g = dict(o=p,h=p+1,l=p-1,c=p,k=live,end=np.arange(180)%9==8)
    s = features(g)
    s['A'][:] = False
    s['A'][62] = True
    s['peak'][62] = 90
    s['B'][71] = True
    held = live.copy()
    held[63:,1] = False
    g['o'][63,2] = np.nan
    w,note = resize(g,s,'B',held,(1,1))
    assert w[62,0]==1 and w[63,:3].tolist()==[.5,0.,1.] and w[72,0]==1.
    assert note[0,4]==2
