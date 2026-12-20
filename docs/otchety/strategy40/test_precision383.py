from itertools import combinations
import numpy as np
from audit_precision383 import adjust, draws, tape


def test_all_subsets():
    for k in range(1,8):
        nums=np.array([1,1,7,9,55,17,0][:k])
        out=adjust(nums,61)
        for i in range(k):
            assert out[i]==min(61,max(j*min(nums[list(g)]) for j in range(1,k+1)
                                  for g in combinations(range(k),j) if i in g))


def test_pruning():
    for seed in range(12):
        x=np.random.default_rng(seed).integers(-80,84,(19,116))
        x[0]+=30
        x[1]+=18
        eligible=np.arange(19)%4!=3
        args=(x,57,eligible,np.arange(19)==5,7)
        a,b,c,d=draws(*args,block=9,batch=250,seed=seed)
        e,f,g,h=draws(*args,block=9,batch=250,seed=seed,prune=False)
        assert np.array_equal(a,e)
        assert np.array_equal(b[c==1750],f[c==1750])
        assert np.all(d<=h) and np.all(c<=g)
        assert np.array_equal(20*d<1751,20*h<1751)
        assert np.all(d[20*d<1751]==h[20*h<1751])
        assert c[5]==1750 and np.any(c==250)


def test_blocks():
    for n in (21,22,42,45):
        rng=np.random.default_rng(42)
        ix=rng.integers(n,size=(300,(n+20)//21))
        for x in (rng.integers(-10,11,n),np.zeros(n,dtype='i8')):
            truth=x[((ix[:,:,None]+np.arange(21))%n).reshape(300,-1)[:,:n]].sum(1)
            assert tape(x,ix,21)==int((truth>=2*x.sum()).sum())


def test_strict():
    for size,success in ((1000,True),(1001,False)):
        assert bool(np.all(20*adjust(np.ones(size,dtype=int),20001)<20001))==success
    assert adjust(np.ones(1000,dtype=int),20000).min()*20==20000
