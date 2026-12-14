import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid.krug297_299 import interaction


def test_response_and_date():
    p = pd.DataFrame(dict(ticker="A",date=pd.Timestamp("2017-01-15"),state=range(8)))
    e = pd.DataFrame(dict(ticker="A",known=pd.to_datetime(["2017-01-15","2017-01-13",
                              "2017-01-10","2017-01-16"]),kind=[279,280,281,280]))
    for n,ids in [(297,[1,3,5,7]),(298,[2,3,6,7]),(299,[3,7])]:
        target = np.zeros((8,3))
        target[ids,0] = np.log(3)
        np.testing.assert_allclose(interaction(p,e,n),target)
