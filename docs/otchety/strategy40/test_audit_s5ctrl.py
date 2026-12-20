"""The external checker must reject a role with plausible but unrelated metadata."""
from copy import deepcopy

import pytest

from audit_s5ctrl import BASE, CHECK, S5, approval, lines, publication, read


def test_grant_does_not_accept_higher_or_premature_counts():
    for role, before in [('author',9459),('independent',9461)]:
        row = approval(role,'1'*64,[before,11091])
        assert row['proof_sha256']==CHECK and row['calls']==2
        for counts in ([before+1,11091],[before,11092],[before-2,11091]):
            with pytest.raises(ValueError,match='counters'):
                approval(role,'1'*64,counts)


def test_fixture_receipt_and_tampering():
    name = 'sample05_cash_04'
    root = BASE/name/'author'
    records = lines(read(S5/(name+'.jsonl')))[5:9]
    seen = set()
    assert publication(root,records,'cash','author',seen)['generated'] is True
    with pytest.raises(ValueError,match='provenance'):
        publication(root,records,'cash','author',seen)
    for i in [1,2]:
        altered = deepcopy(records)
        altered[i]['csv'] = '0'*64
        with pytest.raises(ValueError,match='CSV prefix'):
            publication(root,altered,'cash','author',set())
        altered = deepcopy(records)
        altered[i]['start']['attempt_id'] = '1'*32
        with pytest.raises(ValueError,match='CALL order'):
            publication(root,altered,'cash','author',set())
    altered = deepcopy(records)
    altered[3]['files']['selected/result.json'] = '1'*64
    with pytest.raises(ValueError,match='inventory'):
        publication(root,altered,'cash','author',set())
