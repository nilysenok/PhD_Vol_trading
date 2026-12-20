from pathlib import Path

import pytest

from audit_perf56 import bounds, report


def test_allowance_includes_all_three_stages():
    old,now,speed,limit,books,setup,checks,t3,t5,r3,r5=bounds(4,5,8,21,3)
    assert (old,now,speed,limit)==(30,15,2,2.5)
    assert (t3+books)*3==old and (t5+books)*5==old
    for target,cut in [(3,r3),(5,r5)]:
        assert books+(setup+checks)*(1-cut/100)==pytest.approx(old/target)


@pytest.mark.parametrize('bad',[0.,-1.,float('nan'),float('inf')])
def test_bad_timing(bad):
    with pytest.raises(ValueError):
        bounds(1,2,bad,4,5)


def test_printed_rows():
    document=Path(__file__).with_name('PERF56_REVIEW.md')
    assert [r for r in document.read_text().splitlines() if r.startswith('| S')]==report()
