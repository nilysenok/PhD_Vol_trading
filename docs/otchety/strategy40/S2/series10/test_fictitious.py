"""Non-market regression tests for the preliminary information comparison."""
from dataclasses import replace
from datetime import timedelta
import numpy as np
import pytest
from series10.fictitious import BASE,RAW,QUAD,DELTA,QDELTA,make,evaluate


def test_order_and_eligibility():
    rows=list(make('external'))[:17*15]
    def trial(x):
        return evaluate(x,penalty=.1,quadratic=True)
    t=trial(rows)
    assert [a['n_train'] for a in t['folds'][:7]]==[0,0,0,0,0,17,34]
    assert len(t['models'])==5 and len(t['pairs'])==6
    # Change an unexpired label. All symbols of this order date are purged.
    j=17*3
    assert rows[j].fill
    altered=rows.copy()
    altered[j]=replace(rows[j],gross=-1e5)
    other=trial(altered)
    for (r,first),(_,second) in zip(t['scored'],other['scored']):
        if r.day<=rows[j].known.date():
            assert first==second
    assert t['scored'][-1][1]!=other['scored'][-1][1]
    row=rows[0]
    with pytest.raises(ValueError):
        trial([replace(row,z_at=row.order),*rows[1:]])
    with pytest.raises(ValueError):
        trial([replace(row,gross=1),*rows[1:]])
    with pytest.raises(ValueError):
        trial([replace(row,known=row.order-timedelta(minutes=1)),*rows[1:]])


@pytest.mark.parametrize('case, base, extra', [('copy',BASE,DELTA),('copy',QUAD,QDELTA),
                                              ('product',QUAD,QDELTA)])
def test_residual_copy(case,base,extra):
    rows=list(make(case))[:17*17]
    t=evaluate(rows,penalty=.1,quadratic=True)
    for r,a in t['scored']:
        assert a[base]==a[extra]
    assert t['comparisons'][extra,base]['total']['net_delta']==0


def test_cost_and_arithmetic():
    t=evaluate(make('too_small'),penalty=.1,quadratic=True)
    c=t['comparisons'][QDELTA,QUAD]['total']
    assert c['base_mse']>c['new_mse'] and c['net_delta']==0
    assert t['scored'] and not any(a[RAW].order for _,a in t['scored'])
    t=evaluate(make('external'),penalty=.1,quadratic=True)
    for (left,right),v in t['comparisons'].items():
        sums=[0,0,0]
        for r,choices in t['scored']:
            for side,arm in [(1,left),(-1,right)]:
                if choices[arm].forecast>14 and r.exit:
                    sums[0]+=side*(r.gross-14)
                    sums[1]+=side*r.gross
                    sums[2]+=side*14
        assert np.array_equal(sums,[v['total'][k] for k in ('net_delta','gross_delta','fee_delta')])
