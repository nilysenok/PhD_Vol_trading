import copy

import pytest

from audit_progress232 import records, screens, verify
from audit_resample230 import prefix, run
from audit_stages229 import records as old


def test_reconcile(capsys):
    verify()
    message=capsys.readouterr().out
    for target in ('S2 coverage 714 96','drawdown 11 5 5',"raw 27  ['332A']",
                   "both 3 ['332A', '333B', '333C'] []","stock 3 ['332A', '333B', '333C'] []",
                   'S3 208689 6108 30540','S3 thresholds [9, 9, 9, 8] 8',
                   'S3 K0 equal R2 0 nonpositive 5620 7356'):
        assert target in message


def test_prefix():
    previous=old('resample229_01')
    assert prefix(previous)==records('resample232_01')[:80]
    with pytest.raises(ValueError,match='prefix order'):
        prefix(previous[::-1])
    invalid=copy.deepcopy(previous)
    invalid[1]['calls']=1
    with pytest.raises(ValueError,match='prefix receipt'):
        prefix(invalid)


@pytest.mark.parametrize('stop,filename',[(229,'resample229_99.jsonl'),(270,'resample270_99.jsonl'),
                                        (232,'resample231_99.jsonl')])
def test_invalid_scope_before_output(stop,filename):
    with pytest.raises(ValueError,match='scope'):
        run(stop,filename)


def test_control_is_required_even_after_a_pass_on_own_cash():
    rows=records('cuts337_01')
    keys={r['key'] for r in rows if r['event']=='DETAIL'}
    row=next(r for r in rows if r.get('key')=='332A' and r['mode']=='joint')
    row['delta']['raw'][1]=0
    with pytest.raises(ValueError,match='cohort'):
        list(screens(rows,keys))
    rows.remove(row)
    with pytest.raises(ValueError,match='five complete'):
        list(screens(rows,keys))
