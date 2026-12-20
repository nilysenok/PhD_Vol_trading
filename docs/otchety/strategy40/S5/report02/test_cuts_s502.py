import json
import pandas as pd
import pytest

from report02.export import lines,binding
from report02.cuts import verify_effects
from study02.flow import flat
from s502.exact import matched
from candidate.support import Case


def test_unavailable_is_distinct_from_zero():
    a=Case('2019-02-01','AFLT',4,(1,0),True,0.125)
    b=Case('2019-03-01','AFLT',4,(1,0),False,0.125)
    data=pd.DataFrame([flat(matched(x)) for x in ([],[a],[a,b])])
    verify_effects(data)
    header,rows=map(json.loads,lines(data))
    by=[dict(zip(header['columns'],r)) for r in rows]
    for k in ('num','den','sign','contrast'):
        assert by[0][k] is None and by[1][k] is None
    assert by[2]['num']=='0' and by[2]['den']=='1' and by[2]['sign']==by[2]['contrast']==0
    data.loc[1,'contrast']=0.
    with pytest.raises(ValueError,match='unavailable'):
        verify_effects(data)


def test_no_history_for_synthetic():
    for k in ('cash','positive','matrix'):
        item=binding(k,'01',None)
        assert item['N'] is None and item['trial']=='02'
        with pytest.raises(ValueError):
            binding(k,'01','a'*64)
