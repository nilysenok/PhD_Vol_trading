"""Verify two public CBR representations and metal coverage. No trading inputs."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET

import cbr_fx as fx
from cbr_fx import HERE, ROOT, FIRST, LAST, NoRedirect, need, parts

FX = '5f9374bf72728f2cb2fccb175ab535c27dec6b2e2486dde34bd1c1186f9e2c86'
BASE = 'https://www.cbr.ru/scripts/'
MAX_BYTES = 3_000_000


def sha(data):
    return sha256(data).hexdigest()


def read_fx():
    raw = (HERE / 'fx_01.jsonl').read_bytes()
    need(sha(raw) == FX, 'currency receipt')
    rows = [json.loads(x) for x in raw.splitlines()]
    need(rows[0]['code']['cbr_fx.py'] == sha(Path(fx.__file__).read_bytes()), 'currency method')
    need(rows[1]['url'] == fx.link(FIRST, LAST) and rows[-1]['event'] == 'PASS', 'request')
    data = (ROOT / 'fx_01/all.xml').read_bytes()
    need(sha(data) == rows[2]['sha'], 'currency input')
    values = fx.decode(data, FIRST, LAST)
    need(fx.digest(values) == rows[3]['digest'] == rows[-1]['digest'], 'currency dates')
    return dict(values)


def daily_url(day):
    need(FIRST <= day <= LAST, 'daily interval')
    return BASE + f'XML_daily.asp?date_req={day:%d/%m/%Y}'


def metal_url(a, b):
    need(FIRST <= a <= b <= LAST, 'metal interval')
    return BASE + f'xml_metall.asp?date_req1={a:%d/%m/%Y}&date_req2={b:%d/%m/%Y}'


def get(url, approved):
    need(url in approved, 'unexpected endpoint')
    request = Request(url, headers={'User-Agent':'ResearchSourceCoverage/1.0'})
    with build_opener(NoRedirect).open(request, timeout=30) as resp:
        need(resp.status == 200 and resp.geturl() == url, 'endpoint')
        return resp.read(MAX_BYTES+1)


def parse(raw):
    need(0 < len(raw) <= MAX_BYTES and b'<!' not in raw and b'\0' not in raw, 'invalid XML')
    return ET.fromstring(raw)


def decimal(text):
    need(text is not None and re.fullmatch(r'[0-9]+,[0-9]{1,8}', text), 'value format')
    v = Decimal(text.replace(',', '.'))
    need(v.is_finite() and v > 0, 'amount')
    return v


def validate_daily(raw, day, value):
    xml = parse(raw)
    need(FIRST <= day <= LAST and xml.tag == 'ValCurs' and xml.get('Date') == day.strftime('%d.%m.%Y'), 'effective date')
    found = xml.findall('Valute[@ID="R01235"]')
    need(len(found) == 1, 'USD count')
    usd, = found
    need(usd.findtext('Nominal') == '1' and usd.findtext('CharCode') == 'USD', 'USD unit')
    need(decimal(usd.findtext('Value')) == value, 'different USD')


def metal_decimal(text):
    if text is not None and re.fullmatch(r'[0-9]+', text):
        return decimal(text + ',0')
    return decimal(text)


def decode(raw, a, b):
    need(FIRST <= a <= b <= LAST, 'interval')
    xml = parse(raw)
    need(xml.tag == 'Metall', 'metal root')
    for key, d in [('FromDate', a), ('ToDate', b)]:
        need(xml.get(key) == d.strftime('%Y%m%d'), 'requested period')
    values = {}
    last = {}
    for rec in xml:
        code = rec.get('Code')
        need(rec.tag == 'Record' and code in ('1','2','3','4'), 'identity')
        date_text = rec.attrib['Date']
        fmt = '%Y%m%d' if re.fullmatch(r'\d{8}', date_text) else '%d.%m.%Y'
        day = datetime.strptime(date_text, fmt).date()
        need(day.strftime(fmt) == date_text, 'noncanonical date')
        need(a <= day <= b and (code not in last or day > last[code]), 'metal date')
        last[code] = day
        need([x.tag for x in rec] == ['Buy', 'Sell'], 'metal fields')
        price = metal_decimal(rec.findtext('Buy'))
        need(price == metal_decimal(rec.findtext('Sell')), 'accounting columns differ')
        values[day, code] = price
    need(values and len(last) == 4, 'empty series')
    return values


def stats(full, yearly, fx_dates):
    need(full == yearly, 'annual disagreement')
    report = {}
    for c in ('1', '2', '3', '4'):
        days = sorted(d for d, key in full if key == c)
        counts = [sum(d.year == y for d in days) for y in range(2015, 2022)]
        need(min(counts) >= 200, 'incomplete metal series')
        report[c] = dict(by_year=counts, first=str(days[0]), last=str(days[-1]),
                         n=len(days), shared=len(set(days) & set(fx_dates)),
                         gap=max((v-u).days for u,v in zip(days, days[1:])),
                         digest=fx.digest([(d, full[d, c]) for d in days]))
    return report


def run(attempt):
    need(re.fullmatch('[0-9]{2}', attempt), 'attempt ID')
    base = ROOT / ('metals_' + attempt)
    need(base.resolve() == base and not base.exists(), 'namespace')
    with (HERE / f'metals_{attempt}.jsonl').open('x') as out:
        def log(event, **fields):
            row = dict(event=event, utc=datetime.now(timezone.utc).isoformat(), calls=0, **fields)
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())

        def fetch(name, url):
            log('REQUEST', name=name, url=url)
            raw = get(url, approved)
            log('BYTES', name=name, size=len(raw), sha=sha(raw))
            return raw

        def store(name, raw):
            dest = base / (name + '.xml')
            with dest.open('xb') as f:
                need(f.write(raw) == len(raw), 'write')
                f.flush()
                os.fsync(f.fileno())
            need(sha(dest.read_bytes()) == sha(raw), 'receipt')
            log('VERIFIED', name=name)

        pins = {p.name:sha(p.read_bytes()) for p in (Path(__file__), HERE/'METALS_METHOD.md', Path(fx.__file__))}
        log('START', code=pins, currency=FX, source_checks=2, return_tests=0,
            previous='889bcec096c3350256c2ab64604183664838fb4ee0d0e59a20ad302485112d42',
            header='708661ae0a85237335dd752c706541ba432a1f70a3a88c4f28a4b253268a6d07')
        try:
            values = read_fx()
            checks = [min(d for d in values if d.year == y and d.month == 7) for y in range(2015, 2022)]
            approved = {daily_url(d) for d in checks} | {metal_url(a,b) for _,a,b in parts()}
            need(len(approved) == 15, 'URL coverage')
            base.mkdir(parents=True)
            for day in checks:
                name = 'daily_' + day.isoformat()
                raw = fetch(name, daily_url(day))
                validate_daily(raw,day,values[day])
                store(name,raw)
            log('DAILY', matched=7)
            yearly = {}
            for name,a,b in parts():
                raw = fetch(name, metal_url(a,b))
                if name == 'all':
                    need(sha(raw) == '19f8bf8104e9cf2dc7a73127efef6fc32857f00ba63264b22a691b9ecfc15451', 'changed full source')
                data = decode(raw,a,b)
                store(name,raw)
                if name == 'all':
                    full = data
                else:
                    need(not yearly.keys() & data.keys(), 'overlap')
                    yearly.update(data)
            result = stats(full,yearly,values)
            log('PASS', coverage=result)
            print(result)
        except BaseException as exc:
            log('STOP', error=type(exc).__name__,reason=str(exc)[:120])
            raise


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('attempt')
    run(args.parse_args().attempt)
