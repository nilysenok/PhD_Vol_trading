"""Holm corrections from archived pairwise p; no predictions opened."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

SOURCE=Path('docs/plany/gibrid/paket/G28/POPARNO.csv')
TARGET=Path('docs/plany/gibrid/HOLM_PRIMARY_G28.csv')


def holm(values):
    ordered=sorted(enumerate(values),key=lambda kv:kv[1])
    out=np.zeros(len(values));bound=0.
    for rank,(index,p) in enumerate(ordered):
        bound=max(bound,min(1.,p*(len(values)-rank)))
        out[index]=bound
    return out


def calculate():
    p=pd.read_csv(SOURCE)
    p=p[p.protiv.isin(['HAR-J','XGBoost','LightGBM'])].copy()
    p=p[['period','h','protiv','p2']].reset_index(drop=True)
    p['holm9_components']=np.nan;p['holm3_harj']=np.nan
    for period,g in p.groupby('period'):
        assert len(g)==9 and not g.duplicated(['h','protiv']).any()
        assert g.p2.notna().all(),f'Missing pairwise p: {period}'
        p.loc[g.index,'holm9_components']=holm(g.p2.to_numpy())
        hj=g[g.protiv.eq('HAR-J')]
        assert set(hj.h)=={1,5,22}
        p.loc[hj.index,'holm3_harj']=holm(hj.p2.to_numpy())
    p['source_sha256']=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    return p


if __name__=='__main__':
    import sys
    result=calculate()
    if sys.argv[1:]==['--write']:
        result.to_csv(TARGET,index=False)
    else:
        pd.testing.assert_frame_equal(pd.read_csv(TARGET),result,check_dtype=False,atol=1e-14,rtol=1e-12)
    print(result[result.protiv.eq('HAR-J')].drop(columns='source_sha256').to_string(index=False))
    print('36 archived pairwise p, 4 distinct nine-comparison families: PASS')
