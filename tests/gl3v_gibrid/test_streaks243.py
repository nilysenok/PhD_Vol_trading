import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug243_245 import streaks


def test_streaks():
    p = pd.DataFrame([(i,t,t+1,2. if i else (0.5 if t<4 else 1.))
                      for t in range(10) for i in range(17) if (t,i)!=(2,1)],
                     columns=['ticker','date','tp','rv']).assign(H152_P22=1.)
    q = pd.DataFrame(dict(ticker=[0,0,0,1],date=[1,5,6,9]))
    np.testing.assert_array_equal(streaks(p,q,243)[:,0],[0,0,0,1])
    np.testing.assert_array_equal(streaks(p,q,244)[:,0],[0,.6,0,0])
    np.testing.assert_allclose(streaks(p,q,245)[:,0],[0,-1.2,-.8,0])
