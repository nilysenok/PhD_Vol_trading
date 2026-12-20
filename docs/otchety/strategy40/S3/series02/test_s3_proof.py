import pytest
import s3proof


def test_refuse(monkeypatch,tmp_path):
    monkeypatch.setattr(s3proof,'HERE',tmp_path)
    s3proof.create('feature.py',b'first')
    with pytest.raises(FileExistsError):
        s3proof.create('feature.py',b'second')
    assert (tmp_path/'feature.py').read_bytes()==b'first'
    with pytest.raises(ValueError):
        s3proof.create('../foreign.py',b'second')
