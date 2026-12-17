"""Independent projection/prefix and finite-support tests; artificial values only."""
from datetime import date,timedelta
from decimal import Decimal
from ..source_alfred_bulk_finite.state import selected_state
from ..source_alfred_bulk_finite.finite import compare as finite
from ..source_alfred_bulk_parity.parity import compare as strict
from ..source_alfred_bulk_parity.metadata import ParityStop
from ..source_alfred_bulk_parity_review.pure import bundle,inputs,ROWS,S


def denied(fn):
    try:fn()
    except ParityStop:return
    raise AssertionError('unsafe/mismatched finite certificate accepted')


def reference(cells,vintage,complete=True):
    if not complete:raise ParityStop('NO_COLLECTION')
    d=date.fromisoformat(vintage);lo=d-timedelta(days=21);finite_values={}
    for key,text in cells.items():
        day=date.fromisoformat(str(key))
        if day>d and text not in ('.',''):raise ParityStop('future cell')
    for key,text in cells.items():
        day=date.fromisoformat(str(key))
        if lo<=day<=d and text not in ('.',''):
            x=Decimal(text)
            if not x.is_finite():raise ParityStop('bad numeric')
            finite_values[day]=x
    at=max(finite_values) if finite_values else None
    return dict(api_version='LAST_FINITE21_V1',vintage=vintage,known=at is not None,
        status='KNOWN_FINITE' if at else 'NO_FINITE_IN_WINDOW',value=finite_values[at] if at else None,
        observation_date=str(at) if at else None,age_at_vintage_days=(d-at).days if at else None)


def run():
    D='2014-06-07';later='2018-01-03';cells={'2014-05-30':'10','2014-06-06':'12'}
    base=selected_state(cells,D,True);assert base==reference(cells,D)
    assert set(base)=={'api_version','vintage','known','status','value','observation_date','age_at_vintage_days'}
    # Header-label selection, not first column ordinal; unrelated columns are never read.
    cases=[([D,later],{'2014-05-30':['10','90'],'2014-06-06':['12','99']}),
           ([D],{'2014-05-30':['10'],'2014-06-06':['12']}),
           ([later,D],{'2014-05-29':['31','.'],'2014-05-30':['32','10'],
              '2014-06-06':['33','12'],'2014-06-07':['34',''],'2014-06-08':['35','.']})]
    for labels,grid in cases:
        column={day:values[labels.index(D)] for day,values in grid.items()}
        assert selected_state(column,D,True)==base==reference(column,D)
    # Arbitrary NA-only union rows, before and after D, cannot affect the projection.
    extended=dict(cells)
    for i in range(-40,120):
        day=str(date.fromisoformat(D)+timedelta(days=i))
        if day not in extended:extended[day]='.' if i%2 else ''
    assert selected_state(extended,D,True)==base
    assert selected_state(dict(reversed(list(extended.items()))),D,True)==base
    called=[]
    def spy(x):called.append(x);return Decimal(x)
    denied(lambda:selected_state({**cells,'2014-06-08':'0'},D,True,number=spy));assert not called
    denied(lambda:selected_state({},D,False))
    assert selected_state({},D,True)['status']=='NO_FINITE_IN_WINDOW'
    assert selected_state({'2014-05-16':'7'},D,True)['known'] is False
    assert selected_state({'2014-05-17':'7'},D,True)['age_at_vintage_days']==21
    for token in ('0','-1'):
        assert selected_state({'2014-06-06':token},D,True)['value']==Decimal(token)
    for token in ('NaN','Infinity','malformed'):
        denied(lambda token=token:selected_state({'2014-06-06':token},D,True))
    bindings,bodies=inputs();extra='2014-05-29,.,x\n'+ROWS.replace('2014-06-06,12,UNPARSED_OUTSIDE_REF',
        '2014-06-06,12,UNPARSED_OUTSIDE_REF\n2014-06-07,.,x')
    denied(lambda:strict(bundle(extra),S,bindings,bodies))
    out=finite(bundle(extra),S,bindings,bodies)
    assert out['passed'] and out['strict_grid_parity'] is False and out['selected_state_api_equal']
    assert any(r['bulk']['status']=='CELL_MISSING_TOKEN' and r['solo']['status']=='ABSENT_ROW' for r in out['raw_missing_trace'])
    # Stronger than matching latest quote: an earlier finite mismatch still fails.
    denied(lambda:finite(bundle(ROWS.replace('2014-05-30,10','2014-05-30,10.00000000000000000001')),S,bindings,bodies))
    denied(lambda:finite(bundle('2014-05-29,1,x\n'+ROWS),S,bindings,bodies))
    denied(lambda:finite(bundle(ROWS.replace('2014-05-30,10,UNPARSED_OUTSIDE_REF\n','')),S,bindings,bodies))
    return dict(passed=True,actual_numeric_reads=0,prefix_invariance=True,later_columns_removed_changed_reordered=True,
        NA_union_rows_invariant=True,full_finite_support_not_just_latest=True,strict_failure_not_rewritten=True,
        raw_statuses_kept_distinct=True,empty_not_NO_COLLECTION=True,finite_zero_negative_retained=True,
        future_nonmissing_before_Decimal=True,carrier_features_absent=True,age_reference='VINTAGE_D')
