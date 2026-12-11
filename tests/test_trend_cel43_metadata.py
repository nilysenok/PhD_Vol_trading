"""Frozen historical opening cap43; no opening return/market reads."""
import cel_vorota as V


def test_cap43_fixed121_and_future_tail_never_changes_selection_history(monkeypatch):
    assert type(V.OPENED_BEFORE[43]) is int and V.OPENED_BEFORE[43]==121
    assert V.OPENED_BEFORE[38]==V.OPENED_BEFORE[39]==V.OPENED_BEFORE[40]==V.OPENED_BEFORE[41]==121
    before=dict(V.OPENED_BEFORE)
    for n in (121,137,200):
        rows=[dict(s3=f'S3_meta{i}',s4=f'S4_meta{i}') for i in range(1,n+1)]
        monkeypatch.setattr(V,'read_rows',lambda path,rows=rows:rows)
        assert V.opened_pairs(43)==[(f'S3_meta{i}',f'S4_meta{i}') for i in range(1,122)]
    assert V.OPENED_BEFORE==before

