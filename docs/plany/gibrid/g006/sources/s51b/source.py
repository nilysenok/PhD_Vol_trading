from datetime import datetime, timedelta, date
from hashlib import sha256
from pathlib import Path
import urllib.request as U
import re
import csv


def digest(data):
    return sha256(data).hexdigest()


def sources():
    text = Path('../S51_CHECK.md').read_bytes()
    assert digest(text) == '80391e13a0339a059250893d0cbd4d1652d1e1f2a67b5bb3beaa86419dbb543e'
    rows = []
    for line in text.decode().splitlines():
        if line.startswith('| 201') and 'id_/' in line:
            day, archive, sh = [x.strip() for x in line.split('|')[1:4]]
            release = date.fromisoformat(day)
            cap, url = archive[1:-1].split('](')
            stamp = datetime.fromisoformat(cap).strftime('%Y%m%d%H%M%S')
            assert '2014' <= day[:4] <= '2018' and stamp[:4] < '2020'
            assert stamp[:8] >= day.replace('-', '')
            assert re.fullmatch('https://web.archive.org/web/'+stamp+
                r'id_/https?://www\.federalreserve\.gov(:80)?/monetarypolicy/files/fomcprojtabl'+
                release.strftime('%Y%m%d')+r'\.pdf', url)
            assert re.fullmatch('`[0-9a-f]{64}`', sh)
            rows.append((day, stamp, url, sh[1:-1]))
    assert len(rows) == len(set(r[0] for r in rows)) == 20
    return rows


def available(cap):
    return (datetime.strptime(cap, '%Y%m%d%H%M%S') +
            timedelta(days=2)).strftime('%Y-%m-%dT00:00:00Z')


def check(row, url, body):
    if row[2] != url or row[1] != url.split('/')[4][:14]:
        raise ValueError('capture')
    if digest(body) != row[3] or not body.startswith(b'%PDF'):
        raise ValueError('sha')


class Stop(U.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(row):
    assert row in sources()
    with U.build_opener(Stop).open(row[2], timeout=35) as f:
        assert f.status == 200 and f.geturl() == row[2]
        data = f.read()
        check(row, f.geturl(), data)
        return data


if __name__ == '__main__':
    with open('pin.csv', 'x') as out:
        csv.writer(out).writerows(sources())
