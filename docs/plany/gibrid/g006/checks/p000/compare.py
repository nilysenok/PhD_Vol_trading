"""Полная сверка строк. Выводим несовпадения, не подменяем ими исходный расчёт."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def match(path,expected,key,numeric):
    before=digest(path)
    a=pd.read_csv(path,keep_default_na=False,float_precision='round_trip',dtype='str')
    assert before==digest(path)
    assert len(a)==len(expected) and set(a.columns)==set(expected.columns), (path,a.shape,expected.shape,set(a.columns)^set(expected.columns))
    cols=key.split()
    def canon(df):
        df=df.copy()
        for c in cols:
            df[c]=df[c].astype(str)
        assert not df.duplicated(cols).any()
        return df.set_index(cols).sort_index()
    a,b=map(canon,[a,expected])
    pd.testing.assert_index_equal(a.index,b.index)
    count=0
    peak=0.
    failures=[]
    for c in a:
        if c in numeric:
            x,y=[pd.to_numeric(t[c].replace('',np.nan)).to_numpy(dtype=float) for t in (a,b)]
            assert not np.isinf(x).any() and not np.isinf(y).any()
            eps=numeric[c]
            ok=np.isclose(x,y,atol=eps,rtol=eps,equal_nan=True)
            peak=max(peak,np.max(abs(x[np.isfinite(x)&np.isfinite(y)]-y[np.isfinite(x)&np.isfinite(y)]),initial=0))
        else:
            ok=(a[c]==b[c].fillna('').astype(str)).to_numpy()
        count+=len(ok)
        if not ok.all():
            bad=np.flatnonzero(~ok)
            failures.append((c,len(bad),[(a.index[i],a[c].iloc[i],b[c].iloc[i]) for i in bad[:2]]))
    assert not failures,(path,failures)
    return dict(path=path.name,sha256=before,rows=len(a),keys=len(cols),payload=count,peak=peak)
