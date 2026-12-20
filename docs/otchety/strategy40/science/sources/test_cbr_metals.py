from datetime import timedelta
from decimal import Decimal
import pytest

import cbr_metals as mod
from cbr_metals import FIRST, LAST


def metal(d):
    rows = ''.join(f'<Record Date="{d:%d.%m.%Y}" Code="{c}"><Buy>4,12</Buy><Sell>4,12</Sell></Record>'
                   for c in range(1,5))
    return f'<Metall FromDate="20150101" ToDate="20211230">{rows}</Metall>'.encode()


def test_metals():
    assert len(mod.decode(metal(FIRST),FIRST,LAST)) == 4
    assert mod.decode(metal(FIRST).replace(b'01.01.2015', b'20150101'), FIRST, LAST) == mod.decode(metal(FIRST),FIRST,LAST)
    with pytest.raises(ValueError):
        mod.decode(metal(FIRST).replace(b'20150101',b'01.01.2015'),FIRST,LAST)


@pytest.mark.parametrize('bad',[metal(LAST+timedelta(days=1)), metal(FIRST).replace(b'Code="4"',b'Code="2"'),
                                metal(FIRST).replace(b'Buy>4',b'Buy>5'),metal(FIRST).replace(b'4,12',b'0,00'),
                                metal(FIRST).replace(b'Code="1"',b'Code="5"'),metal(FIRST).replace(b'2015',b'2016')])
def test_bad_metals(bad):
    with pytest.raises(ValueError):
        mod.decode(bad,FIRST,LAST)


def test_daily():
    raw = (b'<ValCurs Date="01.01.2015"><Valute ID="R01235"><Nominal>1</Nominal>'
           b'<CharCode>USD</CharCode><Value>1,12</Value></Valute></ValCurs>')
    mod.validate_daily(raw,FIRST,Decimal('1.12'))
    for wrong in (raw.replace(b'USD',b'EUR'), raw.replace(b'R01235',b'R01236'), raw.replace(b'1,12',b'1,11'),
                  raw.replace(b'2015',b'2016'), raw.replace(b'Nominal>1',b'Nominal>2')):
        with pytest.raises(ValueError):
            mod.validate_daily(wrong,FIRST,Decimal('1.12'))


@pytest.mark.parametrize("text",["0","NaN","0,0","1.","1,","-1",None,"2e3"," 5"])
def test_invalid_amount(text):
    with pytest.raises(ValueError):
        mod.metal_decimal(text)


def test_integer():
    assert mod.metal_decimal("3") == mod.metal_decimal("3,00") == Decimal("3")
    with pytest.raises(ValueError):
        mod.decimal("3")


def test_summary():
    days = [FIRST+timedelta(i) for i in range((LAST-FIRST).days+1)]
    values = {(d,str(c)):Decimal('2') for d in days for c in range(1,5)}
    report = mod.stats(values,dict(values),days[1:])
    assert all(r['shared']==len(days)-1 and r['gap']==1 for r in report.values())
    with pytest.raises(ValueError):
        mod.stats(values,{},days)


def test_scope():
    with pytest.raises(ValueError):
        mod.get('https://other.invalid/', set())
    with pytest.raises(ValueError):
        mod.daily_url(LAST+timedelta(days=1))
    with pytest.raises(ValueError):
        mod.metal_url(FIRST,LAST+timedelta(days=1))
