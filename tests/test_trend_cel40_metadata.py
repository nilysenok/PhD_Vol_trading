"""Round40's fixed historical cap; never reads historical return series."""
import cel_vorota as V


def test_round40_historical_cap_fixed121_not_tail_or_nonstandard_views(monkeypatch):
    assert type(V.OPENED_BEFORE[40]) is int and V.OPENED_BEFORE[40]==121
    older=dict(V.OPENED_BEFORE)
    assert older[38]==older[39]==121 and older[37]==120
    for n in (121,137,200):
        rows=[dict(s3=f'S3_meta{i}',s4=f'S4_meta{i}') for i in range(1,n+1)]
        monkeypatch.setattr(V,'read_rows',lambda path,rows=rows:rows)
        assert V.opened_pairs(40)==[(f'S3_meta{i}',f'S4_meta{i}') for i in range(1,122)]
    assert V.OPENED_BEFORE==older
