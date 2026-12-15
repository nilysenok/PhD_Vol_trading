"""Independent S32: byte isolation before parsing early values. No network."""
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PINS = {
    'SOURCES.json': 'cc1782298dd71b1dcd80f0c9a4cc2dcff2a6b50503178415d5c3da31ab73e21b',
    'SOURCE_USD.csv': '3a413b64d15eb8834ebbafe30ebffca733d0eabafbecacef32cd94a95428d890',
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def isolate(raw, year):
    lines = raw.splitlines(keepends=True)
    out = [lines[0]]
    prior = None
    for line in lines[1:]:
        token = line[:10]
        day = dt.date.fromisoformat(token.decode('ascii'))
        if token != day.isoformat().encode() or line[10:11] != b',':
            raise ValueError('date shape')
        if prior is not None and day <= prior:
            raise ValueError('date order')
        if day > dt.date(2026, 2, 3):
            raise ValueError('source beyond authorized end')
        prior = day
        if dt.date(2014, 1, 1) <= day <= dt.date(year, 12, 31):
            out.append(line)
    return b''.join(out)


def parse(raw):
    rows = list(csv.reader(io.StringIO(raw.decode('utf-8'))))
    out = []
    for row in rows[1:]:
        if len(row) != 2:
            raise ValueError('early schema')
        day, value = dt.date.fromisoformat(row[0]), float(row[1])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('invalid early rate')
        out.append((day, value))
    return out


def available(dates, s):
    return any(s-dt.timedelta(days=10) <= d <= s-dt.timedelta(days=2) for d in dates)


def stats(raw, end):
    records = parse(raw)
    dates = [d for d, _ in records]
    result = []
    for year in [0] + list(range(2014, end+1)):
        start = dt.date(year or 2014, 1, 1)
        finish = dt.date(year or end, 12, 31)
        group = [(d, v) for d, v in records if start <= d <= finish]
        days = (finish-start).days+1
        adjacent = list(zip(group, group[1:]))
        cross = [(records[i-1], x) for i, x in enumerate(records) if i and start <= x[0] <= finish]
        result.append(dict(
            end=end, year=year, rows=len(group),
            first=group[0][0].isoformat() if group else '',
            last=group[-1][0].isoformat() if group else '',
            max_gap=max(((b[0]-a[0]).days for a,b in adjacent),default=0),
            equal=sum(a[1]==b[1] for a,b in adjacent), days=days,
            available=sum(available(dates,start+dt.timedelta(days=i)) for i in range(days)),
            new=sum(start<=d+dt.timedelta(days=2)<=finish for d in dates),
            max_gap_cross=max(((b[0]-a[0]).days for a,b in cross),default=0),
            equal_cross=sum(a[1]==b[1] for a,b in cross),
            new_by_fix=sum(start<=d<=finish and d+dt.timedelta(days=2)<=dt.date(end,12,31) for d in dates),
        ))
    return result


class Synthetic(unittest.TestCase):
    def test_isolation(self):
        early=b'date,rate\n2014-01-01,33\n2016-12-30,60\n'
        for late in [b'2017-01-02,9999\n',b'2017-01-02,\xffinvalid\n',b'']:
            self.assertEqual(isolate(early+late,2016),early)
            self.assertEqual(sha(isolate(early+late,2016)),sha(early))
    def test_order(self):
        for bad in [b'2017-01-02,1\n2017-01-01,bad\n',b'2014-01-01,1\n2014-01-01,1\n']:
            self.assertRaises(ValueError,isolate,b'date,rate\n'+bad,2016)
    def test_bad_early(self):
        for value in [b'-1',b'',b'nan',b'inf',b'0']:
            self.assertRaises(ValueError,parse,b'date,rate\n2016-01-02,'+value+b'\n')
    def test_boundaries(self):
        s=dt.date(2016,3,1)
        for lag,yes in [(1,False),(2,True),(10,True),(11,False)]:
            self.assertEqual(available([s-dt.timedelta(days=lag)],s),yes)
        self.assertFalse(available([],s))
    def test_cross_year(self):
        raw=b'date,rate\n2014-12-31,1\n2015-01-05,1\n2015-01-10,2\n'
        y=next(r for r in stats(raw,2016) if r['year']==2015)
        self.assertEqual((y['new'],y['new_by_fix'],y['equal'],y['equal_cross']),(3,2,0,1))


def run():
    # Restrict paths before any value interpretation; no manifest links followed.
    pins = {}
    for name, expected in PINS.items():
        path = BASE/'krug_26'/name
        if path.is_symlink():
            raise ValueError('symlink prohibited')
        raw = path.read_bytes()
        if sha(raw) != expected:
            raise ValueError('SHA mismatch: '+name)
        pins[name] = sha(raw)
    # Parse only the already verified manifest; references are never opened.
    manifest = json.loads((BASE/'krug_26/SOURCES.json').read_bytes())
    del manifest
    raw = (BASE/'krug_26/SOURCE_USD.csv').read_bytes()
    early = {end:isolate(raw,end) for end in [2016,2018]}
    del raw
    for end,b in early.items():
        with (HERE/f'usd{end}.csv').open('xb') as f:
            f.write(b)
    assert isolate(early[2018],2016)==early[2016]
    values = [r for end,b in early.items() for r in stats(b,end)]
    with (HERE/'stats.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    frozen=dict(source=pins,outputs={n:sha((HERE/n).read_bytes()) for n in ['usd2016.csv','usd2018.csv','stats.csv']},code=sha(Path(__file__).read_bytes()),at=dt.datetime.now(dt.timezone.utc).isoformat())
    with (HERE/'FROZEN.json').open('x') as f:json.dump(frozen,f,indent=2)
    print(json.dumps(frozen,indent=2))


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['run']:
        run()
    else:
        unittest.main(verbosity=2)
