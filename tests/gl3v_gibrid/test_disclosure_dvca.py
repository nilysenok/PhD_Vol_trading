import pytest
from models_v2.gl3v.gibrid.disclosure_dvca import cancelled
from models_v2.gl3v.gibrid.disclosure_pages import records


def test_reversal():
    assert cancelled('CS391 Сообщение об отмене корпоративного действия')
    text = 'Сообщение об отмене корпоративного действия, направленное ранее, просим считать недействительным.'
    assert not cancelled('CS311 Уведомление '+text)
    with pytest.raises(ValueError):
        cancelled(text)


def test_closed_year():
    with pytest.raises(ValueError):
        records(2026)
