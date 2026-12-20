import pandas as pd
import pyarrow.parquet as pq
from s506.inspect06 import footer,differences


def test_footer_only(monkeypatch):
    x=pd.DataFrame(dict(ticker=[],raw=pd.Series([],dtype=object)))
    y=pd.DataFrame(dict(ticker=['A'],raw=['x']))
    a,b=[t.to_parquet(index=False,engine='pyarrow') for t in (x,y)]
    def denied(*a,**kw):
        raise AssertionError('body read')
    for f in ('read','read_row_group','read_row_groups','iter_batches'):
        monkeypatch.setattr(pq.ParquetFile,f,denied)
    m,u=footer(a)
    n,v=footer(b)
    assert (m,n)==(0,1)
    assert [z[:3] for z in u]==[['ticker','double',True],['raw','null',True]]
    assert [z[:3] for z in v]==[['ticker','string',True],['raw','string',True]]
    assert [r[0] for r in differences(u,v)]==[0,1]
    assert differences(u,u)==[]
    assert differences(v,v[:1])==[(1,v[1],None)]
    assert len(differences(v,list(reversed(v))))==2
