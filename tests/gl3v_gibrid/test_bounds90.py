import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug90_92 import evaluate,distance


def panel():
    return pd.DataFrame(dict(date=pd.Timestamp('2016-01-01'),ticker=np.arange(17),rv=np.arange(1.,18.),
                             P=1.,baseline=1.,f_harj=1.,event=False))


def test_geometric_difference():
    p = panel()
    v = list(evaluate(p,90))[0]
    assert v['m17']==pytest.approx(np.log(p.rv.mean())-np.log(p.rv).mean())


@pytest.mark.parametrize('n',[91,92])
def test_free(n):
    p = panel().assign(event=True)
    assert all(v['m17']==0 and v['free']==17 for v in evaluate(p,n))


def test_window():
    p = panel()
    p.loc[3,'event'] = True
    b = pd.concat([p.assign(date=p.date+pd.Timedelta(days=7),event=False),p],ignore_index=True)
    assert distance(b)[3]==7 and np.isinf(distance(b)[4])
    assert [v['free'] for v in evaluate(b,91)]==[1,2,2]
