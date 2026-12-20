"""Source-only check. Fixed ranges, no price panel, prediction or strategy execution."""
import argparse
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from urllib.request import build_opener, HTTPRedirectHandler, Request
from xml.etree import ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]/'data/run/strategy40/sources'
FIRST=date(2015,1,1)
LAST=date(2021,12,30)
URL='https://www.cbr.ru/scripts/XML_dynamic.asp'
CURRENCY='R01235'
MAX=2000000


def need(test,msg):
    if not test:
        raise ValueError(msg)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError('redirect')


def parts():
    yield 'all',FIRST,LAST
    for y in range(2015,2022):
        yield str(y),date(y,1,1),min(LAST,date(y,12,31))


def link(start,stop):
    need(FIRST<=start<=stop<=LAST,'outside window')
    return f'{URL}?date_req1={start:%d/%m/%Y}&date_req2={stop:%d/%m/%Y}&VAL_NM_RQ={CURRENCY}'


def get(start,stop):
    url=link(start,stop)
    request=Request(url,headers={'Accept':'application/xml, text/xml','User-Agent':'ResearchSourceCoverage/1.0'})
    with build_opener(NoRedirect).open(request,timeout=25) as fp:
        need(fp.geturl()==url and fp.status==200,'route')
        return fp.read(MAX+1)


def decode(raw,start,stop):
    need(FIRST<=start<=stop<=LAST and 0<len(raw)<=MAX,'scope')
    need(b'<!' not in raw and b'\x00' not in raw,'XML declaration')
    xml=ET.fromstring(raw)
    need(xml.tag=='ValCurs' and xml.get('ID')==CURRENCY,'currency')
    for key,day in [('DateRange1',start),('DateRange2',stop)]:
        need(xml.get(key)==day.strftime('%d.%m.%Y'),'requested period')
    result=[]
    for node in xml:
        need(node.tag=='Record' and node.get('Id')==CURRENCY,'record')
        current=datetime.strptime(node.attrib['Date'],'%d.%m.%Y').date()
        need(start<=current<=stop and (not result or current>result[-1][0]),'date sequence')
        tags=[x.tag for x in node]
        need(tags in (['Nominal','Value'],['Nominal','Value','VunitRate']),'fields')
        need(node.findtext('Nominal')=='1','unit')
        number=node.findtext('Value')
        need(re.fullmatch(r'[0-9]+,[0-9]{1,8}',number),'decimal form')
        value=Decimal(number.replace(',','.'))
        need(value.is_finite() and value>0,'nonpositive value')
        if 'VunitRate' in tags:
            need(Decimal(node.findtext('VunitRate').replace(',','.'))==value,'per unit')
        result.append((current,value))
    need(result,'empty range')
    return result


def digest(rows):
    return sha256(''.join(f'{d},{v.normalize():f}\n' for d,v in rows).encode()).hexdigest()


def summary(rows,yearly):
    need(rows==yearly,'annual disagreement')
    need(all(FIRST<=d<=LAST for d,_ in rows),'date interval')
    need(all(a[0]<b[0] for a,b in zip(rows,rows[1:])),'order')
    counts={str(y):sum(d.year==y for d,_ in rows) for y in range(2015,2022)}
    need(min(counts.values())>=200,'incomplete year')
    gaps=[(b[0]-a[0]).days for a,b in zip(rows,rows[1:])]
    repeated=sum(a[1]==b[1] for a,b in zip(rows,rows[1:]))
    return dict(by_year=counts,n=len(rows),start=str(rows[0][0]),end=str(rows[-1][0]),
                longest=max(gaps),equal=repeated,repeat_share=repeated/len(gaps),
                usable=sum(d+timedelta(days=1)<=LAST for d,_ in rows),digest=digest(rows))


def run(attempt):
    need(re.fullmatch('[0-9]{2}',attempt),'attempt ID')
    base=ROOT/('fx_'+attempt)
    need(not base.exists() and base.resolve()==base,'path')
    with (HERE/f'fx_{attempt}.jsonl').open('x') as out:
        def log(event,**values):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  calls=0,**values),sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        pins={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'FX_METHOD.md')}
        log('START',code=pins,source='CBR_R01235',source_checks=1,return_tests=0)
        try:
            base.mkdir(parents=True)
            yearly=[]
            for name,start,end in parts():
                log('REQUEST',name=name,url=link(start,end))
                raw=get(start,end)
                pin=sha256(raw).hexdigest()
                log('BYTES',size=len(raw),sha=pin)
                rows=decode(raw,start,end)
                dest=base/(name+'.xml')
                with dest.open('xb') as f:
                    need(f.write(raw)==len(raw),'write')
                    f.flush()
                    os.fsync(f.fileno())
                need(sha256(dest.read_bytes()).hexdigest()==pin,'receipt')
                log('VERIFIED',name=name,n=len(rows),digest=digest(rows))
                if name=='all':
                    full=rows
                else:
                    yearly.extend(rows)
            out_stats=summary(full,yearly)
            log('PASS',**out_stats)
            print(out_stats)
        except BaseException as exc:
            log('STOP',error=type(exc).__name__,reason=str(exc)[:180])
            raise


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('attempt')
    run(args.parse_args().attempt)
