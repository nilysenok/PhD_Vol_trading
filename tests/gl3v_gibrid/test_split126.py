import pandas as pd
import pytest
from models_v2.gl3v.gibrid.select66 import split


@pytest.mark.parametrize('y',[2016,2018])
@pytest.mark.parametrize('h',[1,5,22])
def test_year_boundary(y,h):
    dates = pd.date_range(f'{y-1}-09-01',periods=240)
    p = pd.DataFrame(dict(date=dates[:-h],tp=dates[h:]))
    for n in (126,127,128):
        train,val = split(p,y,n)
        assert train.tp.max()<val.date.min()
        assert val.date.dt.year.eq(y).all() and val.tp.dt.year.eq(y).all()
        assert len(val)==sum(dates.year==y)-h
        with pytest.raises(ValueError):
            split(p[p.date.dt.year<y],y,n)
