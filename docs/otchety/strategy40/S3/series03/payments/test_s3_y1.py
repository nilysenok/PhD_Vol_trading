import y1
import numpy as np
from yscore import size,numerical,stats
from ybase import flow3
from unittest.mock import patch
import author70
from test_stats70 import fixture


def test_k0():
    g = dict(k=np.ones((36,2),bool),o=np.ones((36,2)),month=np.arange(36)//18)
    rights = np.zeros_like(g['k'])
    rights[18:,1] = True
    k0 = y1.original(g,rights)
    k1 = author70.execute(g['o'],g['k'],rights,g['month'],1,1,False)
    assert k0['fills'][18,1]==1 and k1['fills'][20,1]==1 and not k1['held'][18,1]


def test_counts_and_unchanged_filters():
    assert [size(i) for i in range(5)]==[0,3,6,9,11]
    f,books = fixture()
    with patch.object(stats,'_bootstrap_limits',flow3.limits):
        expected = stats.summarize(f,books)
    assert numerical(f,books,'ABC',False)==expected
    del books['C']
    del expected['C']
    assert numerical(f,books,'AB',False)==expected


def test_partial_history():
    from rules108 import score
    from peer108 import score as independent
    dates = np.arange(60)
    k = dates%5>0
    known = np.zeros(len(dates))
    c = 1.+dates*.01
    def both():
        args = dates,k,c,known,dates//10,dates>=0
        x,y = score(*args),independent(*args)
        np.testing.assert_allclose(x,y,equal_nan=True,atol=1.e-12,rtol=0)
        return x
    a = both()
    known[-1] = .2
    np.testing.assert_array_equal(a,both())
