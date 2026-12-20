"""The S3 guard is exercised with empty temp directories, never the real feed."""
import pytest


def test_reject_panel_before_pandas(tmp_path, guarded_reader_factory):
    panel = tmp_path.resolve()/'s3-70'
    panel.mkdir()
    denied = panel/'h1.parquet'
    link = tmp_path/'alias'
    link.symlink_to(panel,target_is_directory=True)
    called = []
    guarded = guarded_reader_factory(called.append,panel)
    for path in [denied,str(denied),link/'h1.parquet',panel, panel/'a/../h1.parquet']:
        with pytest.raises(AssertionError, match='development panel'):
            guarded(path)
    assert not called
    approved = tmp_path/'fake'/'h1.parquet'
    guarded(approved)
    assert called == [approved]
