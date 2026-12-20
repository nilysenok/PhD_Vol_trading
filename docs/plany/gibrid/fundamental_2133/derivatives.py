"""Public MOEX historical availability audit. Six dates only. No market files written."""
import csv
from collections import Counter
import hashlib
import http.client
import io
import json
from pathlib import Path
import ssl
import sys
import time
import urllib.request

DAYS = ('2014-09-01', '2015-09-01', '2016-09-01', '2017-09-01', '2018-09-03', '2017-03-15')
HERE = Path(__file__).with_suffix('.csv')
HOST = 'iss.moex.com'
SITE = 'www.moex.com'
CERT = 'https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt'
# A fixed fingerprint applies to the DER certificate, never to the PEM text.
PIN = 'd26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31'
CODES = dict(RI='RTS', SR='SBRF', AF='AFLT', AL='ALRS', HY='HYDR', LK='LKOH', MN='MGNT',
             ME='MOEX', MT='MTSI', NK='NOTK', RT='RTKM', TT='TATN', VB='VTBR', MX='MIX', Si='Si')
DATES = {'forts': 'RFUD', 'options': 'ROPD'}


def context():
    with urllib.request.urlopen(CERT, timeout=15) as result:
        pem = result.read(16384).decode('ascii')
    if hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).hexdigest() != PIN:
        raise ValueError('CA fingerprint changed')
    return ssl.create_default_context(cadata=pem)


def get(conn, path):
    time.sleep(.2)
    conn.request('GET', path, headers={'User-Agent': 'PhD-MOEX-research/1.0'})
    response = conn.getresponse()
    if response.status != 200:
        raise ValueError((response.status, path))
    return response.read()


def history(conn, day, market):
    assert day in DAYS and conn.host == HOST
    board = DATES[market]
    url = (f'/iss/history/engines/futures/markets/{market}/boards/{board}/securities.json'
           f'?date={day}&from={day}&till={day}&iss.meta=off&start=')
    digest = hashlib.sha256()
    rows = []
    total = None
    while total is None or len(rows) < total:
        raw = get(conn, url + str(len(rows)))
        page = json.loads(raw)
        start, new_total, size = page['history.cursor']['data'][0]
        if total is None:
            total = new_total
        assert start == len(rows) and new_total == total and size > 0 and 0 < total < 50000
        obj = page['history']
        assert len(obj['data']) == min(size, total-start)
        for record in obj['data']:
            entry = dict(zip(obj['columns'], record))
            assert entry['BOARDID'] == board and entry['TRADEDATE'] == day
            rows.append(entry)
        digest.update(hashlib.sha256(raw).digest())
    assert len({r['SECID'] for r in rows}) == total
    return rows, digest.hexdigest()


def positions(day, ctx):
    assert day in DAYS
    c = http.client.HTTPSConnection(SITE, context=ctx, timeout=20)
    raw = get(c, '/ru/derivatives/open-positions-csv.aspx?d='+day.replace('-', '')+'&t=1')
    c.close()
    records = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert records and all(r['moment'] == day for r in records)
    return records, hashlib.sha256(raw).hexdigest()


def summarize(day, market, history_rows, digest, positions_rows, csv_sha):
    types = ['F'] if market == 'forts' else ['C', 'P']
    for code in ('ALL', *CODES):
        sample = [r for r in history_rows if code == 'ALL' or r['SECID'].startswith(code)]
        pos = [r for r in positions_rows if r['contract_type'] in types
               and (code == 'ALL' or r['isin'] == CODES[code])]
        names = Counter(r.get('SHORTNAME', '').split('-')[0] for r in sample if r.get('SHORTNAME'))
        def count(field):
            return sum((r.get(field) or 0) > 0 for r in sample)
        def aggregate(field):
            if not pos or not all(r[field] for r in pos):
                return ''
            return int(sum(float(r[field]) for r in pos))
        yield dict(day=day, board=DATES[market], prefix=code, asset=CODES.get(code, 'ALL'),
                   rows=len(sample), traded=count('NUMTRADES'), close=count('CLOSE'),
                   settle=count('SETTLEPRICE'), theoretical=count('THEOR_PRICE') if market=='options' else '',
                   positive_oi=count('OPENPOSITION'), missing_oi=sum(r['OPENPOSITION'] is None for r in sample),
                   no_trade_settle=sum(not r['NUMTRADES'] and (r['SETTLEPRICE'] or 0)>0 for r in sample),
                   oi_sum=sum(r['OPENPOSITION'] or 0 for r in sample), positions_rows=len(pos),
                   long=aggregate('long_position'), short=aggregate('short_position'),
                   shortname_root=names.most_common(1)[0][0] if names and code != 'ALL' else '',
                   pages_sha256=digest, csv_sha256=csv_sha)


def capture():
    ctx = context()
    with HERE.open('x', newline='') as out:
        writer = None
        for day in DAYS:
            positions_rows, csv_sha = positions(day, ctx)
            for market in DATES:
                conn = http.client.HTTPSConnection(HOST, context=ctx, timeout=20)
                rows, digest = history(conn, day, market)
                conn.close()
                summary = list(summarize(day, market, rows, digest, positions_rows, csv_sha))
                if writer is None:
                    writer = csv.DictWriter(out, list(summary[0]), lineterminator='\n')
                    writer.writeheader()
                writer.writerows(summary)
                out.flush()
                print(day, market, len(rows), summary[0]['traded'], flush=True)


def probes():
    """Compare archived identifiers and short codes at fixed early dates."""
    ctx = context()
    c = http.client.HTTPSConnection(HOST, context=ctx, timeout=20)
    day = DAYS[0]
    for market, code, closes in [('forts', 'RIU4', (117240, 116970, 82)),
                                 ('options', 'RI105000BI4', (13210, 13070, 3))]:
        for suffix in ('', '_2014'):
            path = f'/engines/futures/markets/{market}/boards/{DATES[market]}/securities/{code}{suffix}'
            query = f'from={day}&till={day}&iss.meta=off'
            h = json.loads(get(c, '/iss/history'+path+f'.json?date={day}&'+query))['history']
            b = json.loads(get(c, '/iss'+path+'/candles.json?interval=10&'+query))['candles']
            if not suffix:
                assert not h['data'] and not b['data']
                continue
            assert len(h['data']) == 1
            r = dict(zip(h['columns'], h['data'][0]))
            assert r['TRADEDATE'] == day and r['SECID'] == code+suffix
            bars = [dict(zip(b['columns'], v)) for v in b['data']]
            assert all(x['begin'][:10] == x['end'][:10] == day for x in bars)
            assert (r['CLOSE'], bars[-1]['close'], len(bars)) == closes
            print(r['SECID'], r['CLOSE'], r['SETTLEPRICE'], len(bars), bars[-1]['end'], bars[-1]['close'])
    day = DAYS[-1]
    for asset, count in [('RI', 0), ('RTS', 2), ('MIX', 2)]:
        path = f'/iss/statistics/engines/futures/markets/forts/openpositions/{asset}.json'
        out = json.loads(get(c, path+f'?date={day}&iss.meta=off'))['open_positions']
        records = [dict(zip(out['columns'], v)) for v in out['data']]
        assert len(records) == count and all(r['tradedate'] == day and r['asset'] == asset for r in records)
        for field in ('open_position_long', 'open_position_short'):
            assert sum(r[field] for r in records) == {'RI': 0, 'RTS': 314323, 'MIX': 11565}[asset]
        print(day, asset, len(records))
    c.close()


def check():
    expected = '9bf35c6e2e42fae86cedc4a1a6de99049a4c44d9f23276c3188d7aeddab6ff5b'
    if hashlib.sha256(HERE.read_bytes()).hexdigest() != expected:
        raise ValueError('Snapshot bytes changed. Check raw hashes and data before using this capture.')
    with HERE.open() as file:
        data = list(csv.DictReader(file))
    coverage = {(d, b, p) for d in DAYS for b in DATES.values() for p in ('ALL', *CODES)}
    assert len(data) == len(coverage) and {(r['day'], r['board'], r['prefix']) for r in data} == coverage
    for row in data:
        n = int(row['rows'])
        assert all(0 <= int(row[k]) <= n for k in ('traded', 'close', 'settle', 'positive_oi', 'missing_oi'))
        assert int(row['traded']) + int(row['no_trade_settle']) <= n
        assert int(row['positive_oi']) + int(row['missing_oi']) <= n
        for field in ('pages_sha256', 'csv_sha256'):
            assert len(bytes.fromhex(row[field])) == 32
    for day in DAYS:
        by_day = [r for r in data if r['day'] == day]
        assert len({r['csv_sha256'] for r in by_day}) == 1
        for board in DATES.values():
            group = [r for r in by_day if r['board'] == board]
            assert len({r['pages_sha256'] for r in group}) == 1
            if board == 'ROPD':
                assert all(int(r['theoretical']) == 0 for r in group)
            else:
                assert all(not r['shortname_root'] or r['asset'] == r['shortname_root'] for r in group)
    matched = [r for r in data if r['prefix'] != 'ALL' and r['long'] and r['short']]
    assert len(matched) == 127
    assert all(r['long'] == r['short'] and 2 * int(r['long']) == int(r['oi_sum']) for r in matched)
    assert sum((int(r['rows'])+99)//100 for r in data if r['prefix'] == 'ALL') == 431
    print('PASS 6 dates x 2 boards x 16 summaries, 431 ISS pages, 127 OI reconciliations')


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--capture'], ['--probes']):
        raise SystemExit('Run without arguments for offline checks, --probes for live checks, --capture for fresh collection')
    if sys.argv[1:] == ['--capture']:
        capture()
    if sys.argv[1:] == ['--probes']:
        probes()
    check()
