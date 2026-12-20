from test_95 import sample
import numpy as np
import pandas as pd
from payout100 import signals
import rules100,peer100


def test_calendar():
    cal = np.arange(np.datetime64('2020-05-01'),np.datetime64('2020-05-12'))
    t = pd.DataFrame(dict(ticker=['AFLT']*4,record=pd.to_datetime(['2020-05-08']*4),
                  announce=pd.to_datetime(['2020-05-06','2020-05-07',None,'2020-05-05']),
                  dps=[1.,10.,100.,1000.],godna=[1,1,1,0],godna_korr=[1]*4))
    use = np.ones((len(cal),1),bool)
    use[6] = False
    for m in (rules100,peer100):
        p = m.calendar(t,cal,use,['AFLT'],1.)
        assert p[0,7,0]==1111 and p[1,7,0]==1


def test_forward():
    f,g = sample()
    g['end'] = np.arange(len(g['k']))%9==8
    g['k'] &= np.isfinite(g['c'])
    g['k'][130:140,2] = True
    g['known'] = np.zeros_like(g['o'])
    g['known'][63,0] = 4
    g['o'] = g['o'].copy()
    g['o'][63,0] = g['c'][62,0]-1
    a = signals(g,100)
    assert not a['C'][63,0] and a['C2'][63,0]
    g['known'][450:] = .5
    b = signals(g,100)
    for k in a:
        np.testing.assert_array_equal(a[k][:450],b[k][:450])
