import numpy as np


def test_groups():
    from s3hold import signals
    p = np.ones((90,17))
    r = np.zeros_like(p,bool)
    r[:,:3] = True
    p[8,1] = 2.
    k = r.copy()
    k[27:50,0] = False
    k[45:70,1] = False
    g = dict(k=k,c=p,o=p,right=r,month=np.zeros(90))
    x = signals(g,124)
    assert x['F'][9,1] and not x['A'][9,1] and x['A'][18,1]
    assert x['C'][60,1] and not x['B'][60,2]


def test_shorter():
    from s3hold import signals
    from test_s3_116 import tape
    g,f = tape(130)
    g['c'][::53,4] = g['o'][::53,4] = np.nan
    for i in range(1,len(g['o'])):
        g['k'][i,np.isnan(g['o'][i])] = g['k'][i-1,np.isnan(g['o'][i])]
    x = signals(g,124)
    y = signals({key:v[:450] for key,v in g.items()},124)
    for key in x:
        np.testing.assert_array_equal(x[key][:450],y[key])
