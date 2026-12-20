from datetime import date
import numpy as np
import pytest
from peak324 import locate


def test_identify():
    days=np.array(['2015-01-06','2015-01-07'])
    known=np.array([False,True])
    x=np.array([[5.,5.,5.,0.,0.],[0.,1.,2.,-3.,4.]])
    feed=np.zeros((2,11),int)
    feed[1,0]=1
    feed[1,4:6]=2,16
    feed[1,9:]=date(2015,1,5).toordinal(),date(2015,1,23).toordinal()
    rows=locate(days,known,x,days,feed,1,5.)
    assert rows['X']['offset']==0 and rows['QRES-Q']['values'][-1]==7
    feed[1,9]+=1
    feed[1,4]-=1
    with pytest.raises(AssertionError):
        locate(days,known,x,days,feed,1,5.)
