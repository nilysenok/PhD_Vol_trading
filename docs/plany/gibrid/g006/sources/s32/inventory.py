"""S32. Byte-only source verification followed by isolated early inventories."""
import csv
import datetime as dt
import hashlib
import io
import json
import os
from decimal import Decimal
from pathlib import Path
import re
import stat

HERE = Path(__file__).absolute().parent
BASE = HERE.parents[2]
PIN = {
    'SOURCES.json': 'cc1782298dd71b1dcd80f0c9a4cc2dcff2a6b50503178415d5c3da31ab73e21b',
    'SOURCE_USD.csv': '3a413b64d15eb8834ebbafe30ebffca733d0eabafbecacef32cd94a95428d890',
}
DATES = (2016, 2018)
DAY = dt.timedelta(days=1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_verified(path, expected):
    require(path.is_absolute() and path.resolve(strict=True) == path, 'indirect path')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as f:
        info = os.fstat(f.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'source links or type')
        blob = f.read()
    require(digest(blob) == expected, 'SHA mismatch')
    return blob


def source():
    def read(name):
        return read_verified(BASE/'krug_26'/name, PIN[name])
    usd = json.loads(read('SOURCES.json'))['usd']
    require((usd['normalized_file'], usd['source_id'], usd['first'], usd['last'],
             usd['normalized_sha256']) == ('SOURCE_USD.csv', 'R01235', '2014-01-01',
                                           '2026-02-03', PIN['SOURCE_USD.csv']), 'manifest')
    return read('SOURCE_USD.csv')


def isolate(blob):
    # Split on LF only. The suffix after day 10 is opaque, including invalid UTF-8.
    end = blob.find(b'\n')+1
    require(blob[:end] in (b'date,value\n', b'date,value\r\n'), 'header')
    size = {y:end for y in DATES}
    limits = {y:f'{y}-12-31'.encode('ascii') for y in DATES}
    prev = b''
    while end < len(blob):
        start = end
        stop = blob.find(b'\n',start)
        end = len(blob) if stop == -1 else stop+1
        day = blob[start:start+10]
        require(end-start>=11 and re.fullmatch(rb'[0-9]{4}-[0-9]{2}-[0-9]{2}',day)
                and b'2014-01-01'<=day<=b'2026-02-03' and prev<day,'day order or bounds')
        prev = day
        for y in DATES:
            if day<=limits[y]:
                size[y]=end
    return {y:blob[:size[y]] for y in DATES}


def parse(blob, year):
    require(year in DATES, 'cutoff')
    rows=[]
    for rec in csv.DictReader(io.StringIO(blob.decode('ascii'),newline=''),strict=True):
        require(set(rec)=={'date','value'},'fields')
        d=dt.date.fromisoformat(rec['date'])
        require(2014<=d.year<=year and (not rows or d>rows[-1][0]),'date check')
        require(rec['value'] and re.fullmatch(r'[0-9]+(?:\.[0-9]+)?',rec['value']), 'number')
        x=Decimal(rec['value'])
        require(x.is_finite() and x>0,'nonpositive rate')
        rows.append((d,x))
    require(rows,'empty history')
    return rows


def available(days, first, last):
    cursor=-1
    for i in range((last-first).days+1):
        s=first+i*DAY
        while cursor+1<len(days) and days[cursor+1]<=s-2*DAY:
            cursor+=1
        d=days[cursor] if cursor>=0 and days[cursor]>=s-10*DAY else None
        yield s,d


def audit(rows,end):
    dates=[d for d,_ in rows]
    last=dt.date(end,12,31)
    cal=list(available(dates,dt.date(2014,1,1),last))
    for year in [0,*range(2014,end+1)]:
        def within(d):
            return not year or d.year==year
        block=[(d,x) for d,x in rows if within(d)]
        require(block,'missing year')
        ext=[((d-p).days,int(x==v),within(p)) for (p,v),(d,x) in zip(rows,rows[1:]) if within(d)]
        short=[e for e in ext if e[2]]
        c=[(s,d) for s,d in cal if within(s)]
        yield dict(end=end,year=year,rows=len(block),first=block[0][0],last=block[-1][0],
                   max_gap=max((e[0] for e in short),default=0),equal=sum(e[1] for e in short),
                   days=len(c),available=sum(d is not None for s,d in c),
                   new=sum(d is not None and d+2*DAY==s for s,d in c),
                   max_gap_cross=max((e[0] for e in ext),default=0),
                   equal_cross=sum(e[1] for e in ext),
                   new_by_fix=sum(d+2*DAY<=last for d,x in block))


def save(name,blob):
    with (HERE/name).open('xb') as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    return digest(blob)


def main():
    require(HERE.resolve(strict=True)==HERE and BASE.name=='gibrid'
            and BASE.parents[2].name=='PhD_Vol_trading_gl3v_gibrid','workspace')
    gate=(HERE/'tests.log').read_text()
    require(gate.rstrip().endswith('OK'),'synthetic gate')
    inputs=json.loads((HERE/'preflight.json').read_text())
    for name,pin in inputs.items():
        read_verified(HERE/name if name!='card' else HERE.parent/'S32_CARD.md',pin)
    prefixes=isolate(source())
    pins={y:save(f'usd{y}.csv',prefixes[y]) for y in DATES}
    files={y:read_verified(HERE/f'usd{y}.csv',pins[y]) for y in DATES}
    require(files[2018].startswith(files[2016]),'prefix bytes')
    parsed={y:parse(files[y],y) for y in DATES}
    require(parsed[2016]==[r for r in parsed[2018] if r[0].year<=2016],'prefix values')
    stats=[r for y in DATES for r in audit(parsed[y],y)]
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=stats[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(stats)
    sha=save('stats.csv',buf.getvalue().encode('ascii'))
    frozen=dict(source=PIN,inputs=inputs,prefix=pins,stats=sha,
                at=dt.datetime.now(dt.timezone.utc).isoformat())
    save('FROZEN.json',(json.dumps(frozen,indent=2)+'\n').encode())
    print('PASS prefix bytes, values, date order, coverage and freezes')
    print(pins,sha)

if __name__=='__main__':
    main()
