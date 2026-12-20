import pytest

from audit_s505_study import DIR, FAIL, ORIGINAL, WITNESS, additional, fixtures, lines, read, verify


def test_s505_source_code_receipts():
    from audit_s505_study import bound_code
    c=bound_code(fixtures())
    assert 'runner.py' in c['original'] and 'recheck.py' in c['supplement']
    assert c['matrix']==WITNESS['matrix']


def test_both_original_and_supplement_are_required():
    original = lines(read(DIR/'study505_matrix_01.jsonl',FAIL))
    assert additional(original)['spent']==8028160
    original[-2]['files']['scores']['rows']+=1
    with pytest.raises(ValueError,match='original bindings'):
        additional(original)


def test_wrong_prior_charge():
    code = lines(read(DIR/'study505_cash_01.jsonl',ORIGINAL['cash']))[0]['code']
    with pytest.raises(ValueError,match='publication cost'):
        verify('positive',ORIGINAL['positive'],code,0)


def test_supplement_cannot_displace_failed_journal():
    assert ORIGINAL['matrix']!=WITNESS['matrix']
    with pytest.raises(ValueError):
        verify('matrix',WITNESS['matrix'],{},4161536)
