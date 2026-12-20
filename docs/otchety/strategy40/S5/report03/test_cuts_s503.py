import json
import pandas as pd
import pytest

from report03.export import lines,binding
from report03.cuts import verify_effects
from study03.flow import flat
from s503.coverage import matched
from candidate.support import Case


def test_unavailable_is_distinct_from_zero():
    a=Case('2019-02-01','AFLT',30,(1,0),True,0.125)
    b=Case('2019-03-01','AFLT',30,(1,0),False,0.125)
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


def test_separate_record_gates_and_reverse():
    from report03.cuts import stage
    from study.summary import TARGET
    from study03.relationships import SETS,PAIRS,NAMES
    support=[]
    for p in ('','E_'):
        for r in ('R1','R2'):
            for k in ('A','A_visits','B','B_visits','C','C_visits','CP','CP_direct','CP_reverse'):
                supported=k!='CP_direct'
                support.append(dict(book=p+k,part=r,sign=1 if supported else None,
                            status='SUPPORTED' if supported else 'INSUFFICIENT'))
    delta=pd.DataFrame([dict(a=a,b=b,part=r,net=1.,xs=1.,k=0.,clean=0. if b in ('AR','E_REF') else 1.)
                 for a,b in SETS for r in ('R1','R2')])
    fields=['gate_'+k for k in ['sh','positive','w5','dd','measure']]+['target_'+k for k in TARGET]
    scores=pd.DataFrame([dict(book=k,**dict.fromkeys(fields,1)) for k in NAMES])
    result=stage(dict(differences=delta,support=pd.DataFrame(support),scores=scores))
    assert len(result)==12
    c=result.loc[result.book.isin(['C','E_C'])]
    assert c.record_positive.isna().all() and c.record_coverage.eq(False).all()
    assert result.loc[result.book=='A','money'].eq(False).all()
    assert result.loc[result.book.str.startswith('E_'),'evening'].eq(False).all()
    assert result.loc[result.book=='A','evening'].isna().all()
