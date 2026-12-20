from datetime import date, timedelta
from decimal import Decimal
import json

import pytest

import cbr_fx as fx


def xml(days, first=fx.FIRST, last=fx.LAST):
    head = (f'<?xml version="1.0" encoding="windows-1251"?>'
            f'<ValCurs ID="R01235" DateRange1="{first:%d.%m.%Y}" DateRange2="{last:%d.%m.%Y}" name="Курс">')
    records = ''.join(f'<Record Date="{day:%d.%m.%Y}" Id="R01235"><Nominal>1</Nominal>'
                      '<Value>2,1200</Value><VunitRate>2,12</VunitRate></Record>' for day in days)
    return (head + records + '</ValCurs>').encode('cp1251')


def test_positive():
    assert fx.decode(xml([fx.FIRST, fx.LAST]), fx.FIRST, fx.LAST) == [
        (fx.FIRST, Decimal('2.12')), (fx.LAST, Decimal('2.12'))]
    assert fx.digest([(fx.FIRST, Decimal('2.12'))]) == fx.digest([(fx.FIRST, Decimal('2.120'))])


@pytest.mark.parametrize('bad', [
    [], [fx.FIRST]*2, [fx.LAST, fx.FIRST], [fx.FIRST-timedelta(1)], [fx.LAST+timedelta(1)]])
def test_bad_dates(bad):
    with pytest.raises(ValueError):
        fx.decode(xml(bad), fx.FIRST, fx.LAST)


@pytest.mark.parametrize('before,after', [
    (b'01.01.2015', b'02.01.2015'), (b'R01235', b'OTHER'), (b'Nominal>1', b'Nominal>2'),
    (b'2,1200', b'0,00'), (b'2,1200', b'NaN'), (b'2,1200', b'1,1'),
    (b'<Value>', b'<Unknown/><Value>'), (b'<Record ', b'<!DOCTYPE X><Record ')])
def test_bad_xml(before, after):
    with pytest.raises(ValueError):
        fx.decode(xml([fx.LAST]).replace(before,after), fx.FIRST, fx.LAST)


def test_closed():
    with pytest.raises(ValueError):
        fx.link(fx.FIRST, fx.LAST + timedelta(1))
    with pytest.raises(ValueError):
        fx.NoRedirect().redirect_request()
    assert len(set(fx.link(a,b) for _,a,b in fx.parts())) == 8


def test_run(tmp_path, monkeypatch):
    monkeypatch.setattr(fx, 'ROOT', tmp_path.resolve()/'raw')
    monkeypatch.setattr(fx, 'HERE', tmp_path.resolve())
    (tmp_path/'FX_METHOD.md').write_text('mock')
    def fake(a, b):
        return xml([a + timedelta(i) for i in range((b-a).days + 1)],a,b)
    monkeypatch.setattr(fx, 'get', fake)
    fx.run('01')
    log = [json.loads(row) for row in (tmp_path/'fx_01.jsonl').read_text().splitlines()]
    assert log[0]['event'] == 'START' and log[-1]['event'] == 'PASS'
    assert log[-1]['usable'] + 1 == log[-1]['n'] and log[-1]['repeat_share'] == 1
    assert len(log) == 26 and all(not row['calls'] for row in log)
    with pytest.raises(ValueError):
        fx.run('01')
    monkeypatch.setattr(fx, 'get', lambda a, b: fake(a,b) if b.year==a.year else xml([a],a,b))
    with pytest.raises(ValueError,match='annual'):
        fx.run('02')
    assert json.loads((tmp_path/'fx_02.jsonl').read_text().splitlines()[-1])['event'] == 'STOP'
