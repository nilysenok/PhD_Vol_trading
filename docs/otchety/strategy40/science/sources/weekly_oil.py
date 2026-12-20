"""Source coverage only, isolated from trading, predictions and closed periods."""
import argparse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import build_opener, Request

from cbr_fx import HERE, ROOT, FIRST, LAST, NoRedirect, need

PREFIX = 'https://www.eia.gov/petroleum/supply/weekly/archive/'
LIMIT = 2_000_000


def calendar():
    first = date(2015, 1, 7)
    for i in range(0, (LAST - first).days + 1, 7):
        day = first + timedelta(days=i)
        yield day, tuple(day + timedelta(days=j) for j in range(3)
                         if day + timedelta(days=j) <= LAST)


def link(day):
    need(type(day) is date and FIRST <= day <= LAST and 2 <= day.weekday() <= 4, 'date')
    return PREFIX + day.strftime('%Y/%Y_%m_%d/pdf/highlights.pdf')


def digest(data):
    return sha256(data).hexdigest()


def validate(day, url, mime, body):
    need(link(day) == url and mime == 'application/pdf', 'different address or type')
    need(1000 < len(body) <= LIMIT and body.startswith(b'%PDF-')
         and b'%%EOF' in body[-1024:], 'pdf envelope')
    return digest(body)


def fetch(day):
    url = link(day)
    request = Request(url, headers={'User-Agent': 'ResearchSourceCoverage/1.0'})
    with build_opener(NoRedirect).open(request, timeout=16) as response:
        need(response.status == 200, 'unexpected status')
        body = response.read(LIMIT+1)
        checksum = validate(day, response.geturl(), response.headers.get_content_type(), body)
        return body, checksum, response.headers.get('Last-Modified')


def emit(out, event, **info):
    stamp = datetime.now(timezone.utc).isoformat()
    print(json.dumps(dict(event=event, utc=stamp, **info), sort_keys=True), file=out, flush=True)
    os.fsync(out.fileno())


def collect(folder, out, grid, download, pause):
    seen = set()
    absent = []
    counts = Counter()
    failures = 0
    for anchor, days in grid:
        for day in days:
            pause(0.35)
            emit(out, 'REQUEST', anchor=str(anchor), url=link(day))
            try:
                body, checksum, modified = download(day)
            except HTTPError as exc:
                if exc.code not in {404, 410, 500, 502, 503, 504}:
                    raise
                emit(out, 'UNAVAILABLE', day=str(day), status=exc.code)
                if exc.code >= 500:
                    pause(1.0)
                continue
            except (TimeoutError, URLError) as exc:
                emit(out, 'NETWORK', day=str(day), reason=str(exc))
                pause(1.0)
                continue
            need(checksum not in seen, 'repeated issue')
            target = folder/f'{day}.pdf'
            with target.open('xb') as f:
                f.write(body)
            need(checksum == digest(target.read_bytes()), 'copy')
            emit(out, 'FILE', day=str(day), anchor=str(anchor), sha=checksum,
                 modified=modified, size=len(body))
            counts[day.weekday()] += 1
            seen.add(checksum)
            failures = 0
            break
        else:
            absent.append(str(anchor))
            emit(out, 'MISSING', anchor=str(anchor))
            failures += 1
            need(failures < 3, 'three successive missing weeks')
    need(len(seen)+len(absent) == len(grid), 'weekly coverage')
    return dict(counts=dict(counts), missing=absent, files=len(seen))


def main(trial):
    need(re.fullmatch(r'[0-9]{2}', trial), 'trial')
    pins = {k:digest((HERE/k).read_bytes()) for k in ('weekly_oil.py','WEEKLY_METHOD.md','cbr_fx.py')}
    name = 'weekly_' + trial
    grid = tuple(calendar())
    need(len(grid) == 365, 'grid')
    with (HERE/(name+'.jsonl')).open('x') as out:
        emit(out, 'START', calls=0, code=pins, trial=trial, weeks=len(grid))
        try:
            folder = ROOT/name
            folder.mkdir(parents=True, exist_ok=False)
            result = collect(folder, out, grid, fetch, time.sleep)
            need(all(v==digest((HERE/k).read_bytes()) for k,v in pins.items()), 'method')
            emit(out, 'COMPLETE' if not result['missing'] else 'PARTIAL', calls=0, **result)
            print(result)
        except BaseException as exc:
            emit(out, 'STOP', calls=0, reason=str(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('trial')
    main(parser.parse_args().trial)
