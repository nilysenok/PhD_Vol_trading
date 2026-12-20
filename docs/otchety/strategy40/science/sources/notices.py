"""Re-check only the published calendars in the four fixed CBR lists. No price inputs."""
import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import html
import io
import json
import os
from pathlib import Path
import re
import time
from urllib.request import build_opener, HTTPRedirectHandler

HOME = Path(__file__).resolve().parent
PINS = {
    '1516': 'e445fb0c2a3ba8600ff3d62e14e97a99128ac033efd9c58a545cfbfa14bbf29a',
    '1718': '0fb50139e64ab7544e59f94c3241aa6db053b00b65f1e64072edc74f256b477d',
    '1920': '88bb521481b5b55963c2f71f9a9daa4858095f4cb6dcfffc4d858242fa5735cb',
    'edges': 'f582b6d78c0b6e0e40ed28ef4949682561a0544bb433bf33c8b5f5f69bc5071b',
}
MONTHS = 'января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError('redirect')


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(s):
    return sha256(s).hexdigest()


def records():
    rows = []
    for key,pin in PINS.items():
        raw = (HOME/f'cbr_dates_{key}.csv').read_bytes()
        check(digest(raw)==pin, key)
        for row in csv.DictReader(io.StringIO(raw.decode('utf-8'))):
            a, b = [date.fromisoformat(row[k]) for k in ('published_day','next_day')]
            check(date(2014,12,1)<=a<b and date(2015,1,1)<=b<=date(2021,12,30),'dates')
            check(row['next_time']=='13:30' and row['published_time']=='00:00:00','clock')
            phrase = f'запланировано на {b.day} {MONTHS[b.month-1]} {b.year} года'
            check(row['evidence'].rstrip('.')==phrase,'date in notice')
            check(re.fullmatch(r'https://www\.cbr\.ru/press/(pr|PR)/\?file=[a-zA-Z0-9_-]+\.htm',row['url']),'url')
            rows.append((a,b,row['url'],phrase))
    rows.sort()
    check(len(rows)==len(set(r[2] for r in rows))==56,'registry')
    check(Counter(b.year for _,b,*_ in rows)=={year:8 for year in range(2015,2022)},'coverage')
    check(all(u[1]==v[0] for u,v in zip(rows,rows[1:])), 'chain')
    return rows


def upcoming(rows, asof):
    """Use only the last prior announcement. No backfill on the day of its release."""
    check(type(asof) is date and date(2015,1,1)<=asof<=date(2021,12,30),'scope')
    r = max((r for r in rows if r[0] < asof), key=lambda x:x[0], default=None)
    return r[1] if r and asof<=r[1] else None


def evidence(raw,a,phrase):
    check(len(raw)<2_000_000, 'page size')
    flat = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', raw.decode('utf-8'))).split())
    moment = a.strftime('%d.%m.%Y')+' 00:00:00'
    check(moment in flat, 'date label')
    i = flat.lower().find(phrase)
    check(i>=0, 'next date')
    window = flat[i:i+280]
    check(re.search(r'13[:.]30\s*(?:по московскому времени|мск|по мск)',window,re.I),'planned time')
    return digest((moment+' '+phrase+' 13:30 MSK').encode())


def summary(rows):
    lag = [(b-a).days for a,b,*_ in rows]
    return dict(n=len(rows),min_lag=min(lag),max_lag=max(lag),
                dow=dict(sorted(Counter(str(b.isoweekday()) for _,b,*_ in rows).items())),
                s2=[sum(lo<=b<=hi for _,b,*_ in rows) for lo,hi in
                    [(date(2015,3,27),date(2018,12,31)),(date(2019,1,1),date(2021,12,30))]])


def verify_web(attempt):
    check(re.fullmatch('[0-9]{2}',attempt),'attempt ID')
    with (HOME/f'notices_{attempt}.jsonl').open('x') as out:
        def log(event,**values):
            print(json.dumps(dict(event=event,calls=0,return_tests=0,
                                  utc=datetime.now(timezone.utc).isoformat(),**values),
                             sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code=digest(Path(__file__).read_bytes()),lists=PINS)
        try:
            rows = records()
            client = build_opener(NoRedirect)
            missed = []
            for a,b,url,phrase in rows:
                try:
                    with client.open(url,timeout=12) as res:
                        check(res.status==200 and res.geturl()==url,'route')
                        raw = res.read(2_000_000)
                    key = evidence(raw,a,phrase)
                    log('VERIFIED',day=str(a),next_day=str(b),raw=digest(raw),fact=key)
                except (OSError,ValueError) as err:
                    missed.append(str(a))
                    log('MISSING',day=str(a),kind=type(err).__name__,reason=str(err)[:80])
                time.sleep(.15)
            log('INCOMPLETE' if missed else 'PASS',missing=missed,**summary(rows))
        except BaseException as e:
            log('STOP',error=type(e).__name__)
            raise


if __name__ == '__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--verify-web',metavar='NN')
    opt=args.parse_args()
    if opt.verify_web:
        verify_web(opt.verify_web)
    else:
        print(summary(records()))
