"""The ranking check uses public totals, with artificial inputs only in tests."""
import pytest
from audit_removals504 import audit
from test_audit_s504_totals import example


def sample(mode):
    return {k:example(mode,k) for k in ('tail','clock','scores','composition')}


@pytest.mark.parametrize('mode',['cash','positive','matrix'])
def test_joint_cut_can_be_empty(mode):
    out,_,maximum=audit(sample(mode))
    assert len(out)==36 and maximum<2e-12
    if mode=='cash':
        assert all(not q['both'] and not q['removed_pp'] for q in out.values())


def test_omitted_aggregate_with_fills():
    rows=sample('positive')
    rows['composition'].clear()
    with pytest.raises(ValueError,match='component fills'):
        audit(rows)


def test_wrong_number_or_amount_removed():
    rows=sample('matrix')
    row=next(r for r in rows['tail'] if r['book']=='E_A' and r['top']==5)
    row['n']+=1
    with pytest.raises(ValueError,match='removal count'):
        audit(rows)
    row['n']-=1
    row['left']+=0.1
    row['removed']-=0.1
    with pytest.raises(ValueError,match='cash mismatch'):
        audit(rows)
