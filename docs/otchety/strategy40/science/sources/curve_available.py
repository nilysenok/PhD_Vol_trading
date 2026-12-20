"""Use only earlier witnessed publication days. Do not expose the associated loan data."""
from bisect import bisect_left
from datetime import date
from xml.etree import ElementTree as ET
import curve_clock as c

FIRST=date(2017,9,11)
CHANGE=date(2018,1,3)
RU={
    'ruonia_02/all.xml':'195453c24f91b868334a79b68afe9c8e89b4682f487ba3181ff875980633864d',
    'ruonia_02.jsonl':'665f6f0bfd7ec1c10b5b1b58ec7702667f1058c6b537c5fcece8b6a3ba0451e2',
    'ruonia_check_01.jsonl':'065018e4d2051e292453c2f53f3e7573aa1fa6bef2b71fe4295204613faf8188',
    'curve_check_02.jsonl':'ca99201cbb32556d7b65de6e87b60ab51ef051f5cb33c61d1465c5181ebdbe0f'
}


def spec():
    grid=c.spec()
    c.need(grid['curve_clock.py']=='2077b6ecf9bd1c99b6fc9f29df9f4acc2fb7418151e2203777138dced71d0479','clock')
    return {**grid,**RU,'curve_available.py':c.digest(c.HERE/'curve_available.py')[1]}


def schedule(raw):
    c.need(b'<!' not in raw and b'\x00' not in raw,'XML')
    return tuple(sorted(date.fromisoformat(x.text[:10]) for x in
                        ET.fromstring(raw).findall('.//{*}DateUpdate') if x.text))


def delayed(grid,publications):
    days=tuple(publications)
    c.need(days and all(type(p) is date and FIRST<p<=date(2021,12,30) and
           (i==0 or p>days[i-1]) for i,p in enumerate(days)),'distinct dates')
    def view(day,strict=False):
        c.need(type(day) is date and c.FIRST<=day<=date(2021,12,30) and type(strict) is bool,'morning')
        i=bisect_left(days,day)
        if not i:
            return ()
        edge=days[i-1]
        lower=CHANGE if strict else FIRST
        # edge < day, hence t < edge already implies t <= day - 2.
        return tuple(v for v in grid(day) if lower<=v[0]<edge)
    return view


def load(gate):
    pins=spec()
    c.need(gate(dict(pins)) is True,'active START')
    for key,pin in RU.items():
        raw,got=c.digest((c.RAW if '/' in key else c.HERE)/key)
        c.need(got==pins[key]==pin,'SHA')
        if key.endswith('.xml'):
            days=schedule(raw)
    c.need(len(days)==1053 and days[0]==date(2017,9,12),'publication dates')
    grid=c.load(lambda p:p.items()<=pins.items() and gate(dict(pins)) is True)
    ready=delayed(grid,days)
    c.need(pins==spec() and gate(dict(pins)) is True,'closed gate')
    return ready
