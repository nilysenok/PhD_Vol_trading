"""Охват межбанковских ставок. Без обращений к рынку акций и торговых расчётов."""
from datetime import date
from decimal import Decimal
import os
import re
from urllib.request import build_opener,Request
from xml.etree import ElementTree as ET

from cbr_fx import HERE, ROOT, need, NoRedirect
from bank_shape import digest, write
from ruonia_shape import SERVICE, NS, SOAP

START=date(2015,1,1)
END=date(2021,12,24)
LIMIT=16*2**20
TERMS=('d1','d7','d30','d90','d180','d360')
ACTION='MKRXML'


def parts():
    yield 'all',START,END
    for y in range(2015,2022):
        yield str(y),date(y,1,1),min(date(y,12,31),END)


def request(a,b):
    need(type(a) is date and type(b) is date and START<=a<=b<=END,'dates')
    data=(f'<?xml version="1.0" encoding="utf-8"?>'
          f'<soap:Envelope xmlns:soap="{SOAP}"><soap:Body><{ACTION} xmlns="{NS}">'
          f'<fromDate>{a}T00:00:00</fromDate><ToDate>{b}T00:00:00</ToDate>'
          f'</{ACTION}></soap:Body></soap:Envelope>').encode()
    return Request(SERVICE,data=data,headers={'Content-Type':'text/xml; charset=utf-8',
        'SOAPAction':'"'+NS+ACTION+'"','User-Agent':'ResearchSourceCoverage/1.0'})


def number(t):
    need(re.fullmatch(r'-?\d+(?:\.\d+)?',t or ''),'decimal')
    return Decimal(t)


def parse(raw,a,b):
    need(0<len(raw)<=LIMIT and b'<!' not in raw and b'\x00' not in raw,'XML')
    env=ET.fromstring(raw)
    need(env.tag==f'{{{SOAP}}}Envelope','envelope')
    body,=env.findall(f'{{{SOAP}}}Body/{{{NS}}}{ACTION}Response/{{{NS}}}{ACTION}Result')
    block,=list(body)
    tag=lambda e:e.tag.split('}')[-1]
    need(tag(block)=='mkr_base' and len(block),'schema')
    data={}
    for rec in block:
        m={tag(v):v.text for v in rec}
        need(tag(rec)=='MKR' and len(m)==len(rec) and all(len(e)==0 for e in rec) and
             {'CDate','p1'}<=set(m)<={'CDate','p1',*TERMS},'fields')
        stamp=m['CDate']
        need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T00:00:00(?:[+-]\d\d:\d\d|Z)?',stamp or ''),'day')
        d=date.fromisoformat(stamp[:10])
        k=number(m['p1'])
        need(a<=d<=b and k in range(1,17) and (d,k) not in data,'key')
        data[d,int(k)]=tuple(number(m[t]) if t in m else None for t in TERMS)
    return data


def coverage(data,a,b):
    dates=sorted({d for d,k in data if a<=d<=b and k in (3,4,5,6,7,8)})
    def series(k):
        return {d:data[d,k][0] for d in dates if (d,k) in data and data[d,k][0] is not None}
    total,ig,low=map(series,(3,4,7))
    delta={d:(low[d]-ig[d])*100 for d in low.keys() & ig.keys()}
    adjacent=[(x,y) for x,y in zip(dates,dates[1:]) if (y-x).days<=4 and x in delta and y in delta]
    return dict(days=len(dates),d1=[len(series(k)) for k in (3,4,7,5,6,8)],
                pair=len(delta),triple=len(delta.keys() & total.keys()),
                months=len({(d.year,d.month) for d in delta}),
                changes=len(adjacent),changed_months=len({(y.year,y.month) for x,y in adjacent}),
                robust=sum(abs(delta[y]-delta[x])>2 for x,y in adjacent),
                mismatch=[len(series(k).keys()^series(v).keys()) for k,v in ((3,5),(4,6),(7,8))])


def run():
    base=ROOT/'miacr_01'
    need(not base.exists() and base.resolve()==base,'path')
    names=('miacr.py','test_miacr.py','MIACR.md','bank_shape.py','ruonia_shape.py','cbr_fx.py')
    pins=lambda:{k:digest((HERE/k).read_bytes()) for k in names}
    code=pins()
    with (HERE/'miacr_01.jsonl').open('x') as out:
        write(out,'START',code=code,service=SERVICE,action=ACTION,first=str(START),last=str(END))
        try:
            base.mkdir()
            combined={}
            for name,a,b in parts():
                r=request(a,b)
                write(out,'REQUEST',name=name,first=str(a),last=str(b),query=digest(r.data))
                with build_opener(NoRedirect).open(r,timeout=60) as f:
                    need(f.status==200 and f.geturl()==SERVICE,'route')
                    raw=f.read(LIMIT+1)
                write(out,'RECEIVED',name=name,size=len(raw),sha=digest(raw))
                content=parse(raw,a,b)
                path=base/(name+'.xml')
                with path.open('xb') as f:
                    need(f.write(raw)==len(raw),'short')
                    f.flush()
                    os.fsync(f.fileno())
                need(path.read_bytes()==raw,'storage')
                if name=='all':
                    full=content
                else:
                    need(not combined.keys()&content.keys(),'year overlap')
                    combined.update(content)
                write(out,'FILE',name=name,keys=len(content),coverage=coverage(content,a,b))
            need(full==combined and code==pins(),'annual reconciliation')
            r1=coverage(full,START,date(2018,12,31))
            r2=coverage(full,date(2019,1,1),END)
        except BaseException as ex:
            write(out,'STOP',kind=type(ex).__name__,reason=str(ex)[:120],status=getattr(ex,'code',None))
            raise
        write(out,'PASS',keys=len(full),R1=r1,R2=r2)
        print(r1,r2)


if __name__=='__main__':
    run()
