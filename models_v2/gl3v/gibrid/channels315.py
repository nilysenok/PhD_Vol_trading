"""Разложение прогнозной поправки без использования результата."""
import sys
import pandas as pd
import numpy as np
from .g005_outputs import ROOT,DATA
from .round_report import save


def channels(p):
    terms = pd.DataFrame(dict(normal=p.normal-p.normal0,
                       prob=(p.prob-p.prob0)*(p.sizeJ+p.sizeJ0)/2,
                       sizeJ=(p.sizeJ-p.sizeJ0)*(p.prob+p.prob0)/2))
    np.testing.assert_allclose(terms.sum(axis=1),
            p.normal+p.prob*p.sizeJ-(p.normal0+p.prob0*p.sizeJ0),atol=1.e-13,rtol=1.e-13)
    return terms.abs().mean().rename_axis('channel').reset_index(name='mean_abs')


if __name__=='__main__':
    n = int(sys.argv[1])
    q = pd.read_parquet(DATA/f'krug_{n}/H{n}_P22_T2019_h22.parquet')
    a = channels(q)
    save(ROOT/f'deep_{n}/CHANNELS.csv',a.to_csv(index=False),'--check' in sys.argv)
    print(a)
