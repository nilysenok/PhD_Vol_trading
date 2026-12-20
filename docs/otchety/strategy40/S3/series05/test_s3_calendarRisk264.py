import numpy as np
from calendarRisk264 import align,blocks,named


def test_wrap():
    class Fixed:
        def integers(self,n,size):
            assert n==6 and size==(10000,2)
            return np.tile([5,1],(10000,1))
    vals,start,count = blocks(Fixed(),np.arange(6,dtype=float),np.arange(6)!=0)
    assert vals[0]==(5+1+1+2+3)/5
    assert count[0].tolist()==[1,2,1,1,0,1]


def test_scale():
    a,b = np.array([[10.,6],[4,2]]),np.array([[2.,3],[5,1]])
    assert align(a,b).tolist()==[3.,-3.]
    b[:,1] = [3.,3.]
    assert align(a,b)[0]!=align(a[:1],b[:1])[0]
    assert named(620)=='2021-09'
