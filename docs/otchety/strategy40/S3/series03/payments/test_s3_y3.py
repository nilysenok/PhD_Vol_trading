from y3 import reconcile,weight
import numpy as np
from test_s3_126 import tape
from ycheck import MAP


def test_mapping_and_censoring():
    n = 9*160
    g = tape(n)
    start = 9*144
    g['right'][:start] = False
    g['k'] = g['right'].copy()
    g['k'][start+40:start+50] = False
    g['month'][start:] = 50
    g['div'][start+9,0] = 4.
    g['c'][start+4:,1] = 97.
    g['l'] = np.minimum(g['c'],g['o'])
    models,note = reconcile(3,None,g)
    assert set(models)==set(MAP[3])|{'K0','K1'}
    records = note['A']['signal_trades']
    assert len(records)==3 and records[0,3]>1
    for key in MAP[3]:
        x,w = weight(3,key,g,(1,1))
        assert not w[:start].any()
        assert np.array_equal(x['held'],w>0)
