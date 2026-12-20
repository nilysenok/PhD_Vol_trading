"""One-field tampering on synthetic mock documents only. No path to R."""
import pytest
from strict05 import bound as b


def packet():
    return dict(witness=dict(b.second.OLD,num='01',matrix=b.MATRIX))


@pytest.mark.parametrize('which',['cash','positive','matrix','num'])
def test_tamper_attestation(which):
    d=packet()
    d['witness'][which]='b'*64
    with pytest.raises(ValueError,match='synthetic witness'):
        b.witnesses(d,b.code())


@pytest.mark.parametrize('empty',['cash','positive','matrix'])
def test_original_journal(monkeypatch,empty):
    before=b.code()
    second=b.second
    def read(path,pin):
        if pin==second.OLD[empty]:
            monkeypatch.setattr(second,'checked_bytes',lambda f:b'changed')
            return real(path,pin)
        return []
    real=second.read
    monkeypatch.setattr(second,'read',read)
    monkeypatch.setattr(b.first,'validate',lambda *args:None)
    with pytest.raises(ValueError,match='evidence binding'):
        b.witnesses(packet(),before)


@pytest.mark.parametrize('target',['matrix_front.py','recheck.py','METHOD.md','test_recheck_s505.py'])
def test_auxiliary(monkeypatch,target):
    before=b.code()
    original=b.second.checked_bytes
    monkeypatch.setattr(b.second,'checked_bytes',lambda f:b'changed' if f.name==target else original(f))
    with pytest.raises(ValueError,match='synthetic witness'):
        b.witnesses(packet(),before)


def test_matrix_receipt(monkeypatch):
    monkeypatch.setattr(b.second,'checked_bytes',lambda f:b'changed')
    with pytest.raises(ValueError,match='evidence binding'):
        b.supplement([])


def test_bound_before_reading_real(monkeypatch):
    monkeypatch.setattr(b,'checked_bytes',lambda path:b'changed')
    with pytest.raises(ValueError,match='synthetic witness'):
        b.witnesses(packet(),dict(bound='f'*64))
