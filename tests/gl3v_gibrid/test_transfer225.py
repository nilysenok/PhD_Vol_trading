import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug222_224 import relative


def test_new_query_date():
    p = pd.DataFrame([(i,t,t+1,1.+2*(i==0),1.) for t in (1,2,3,6)
                      for i in range(17)],columns=['ticker','date','tp','rv','H152_P22'])
    q = pd.DataFrame(dict(ticker=[0,0],date=[5,6]))
    for n in (222,223,224):
        for (_,N,v,b),(_,_,v1,b1) in zip(relative(p,n,q),relative(p,n)):
            np.testing.assert_array_equal(N,3)
            np.testing.assert_array_equal(v,v1[-17])
            np.testing.assert_array_equal(b,b1[-17])
