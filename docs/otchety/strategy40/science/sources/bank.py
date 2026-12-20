"""Only R development data, no stock prices or labels. Budget is eight dated GETs."""
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal
import json
import re
from xml.etree import ElementTree as ET

from cbr_fx import FIRST, LAST, ROOT, HERE, need, parts, MAX
from bank_shape import link, get, write, digest, pins

SHAPE='67528ccd41aebffea5bef6dfb13036cfcd1c0bf24766100bc4bdb0d7d68a4c2b'


def day(s):
    fmt='%Y%m%d' if re.fullmatch('[0-9]{8}',s) else '%d.%m.%Y'
    d=datetime.strptime(s,fmt).date()
    need(d.strftime(fmt)==s,'date format')
    return d


def number(s):
    need(s is not None and re.fullmatch('[0-9]+([.,][0-9]{1,8})?',s),'number format')
    return Decimal(s.replace(',','.'))


def parse(raw,a,b):
    need(0<len(raw)<=MAX and b'<!' not in raw and b'\x00' not in raw,'XML')
    xml=ET.fromstring(raw)
    need(xml.tag=='Ostat' and set(xml.attrib)=={'FromDate','ToDate','name'},'root')
    need(FIRST<=a<=b<=LAST and day(xml.get('FromDate'))==a and day(xml.get('ToDate'))==b,'dates')
    rows=[]
    for rec in xml:
        need(rec.tag=='Record' and set(rec.attrib)=={'Date'},'record')
        current=day(rec.get('Date'))
        need(a<=current<=b and (not rows or rows[-1][0]<current),'date order')
        need([r.tag for r in rec]==['InRussia','InMoscow'] and
             not any(r.attrib or len(r) for r in rec),'regions')
        total,region=(number(r.text) for r in rec)
        need(total>0 and total>=region>=0,'subtotal')
        rows.append((current,total,region))
    need(rows,'empty input')
    return rows


def valid(rows,n,extra=False):
    """Exclude the full dependency window, even if the invalid date is in the middle."""
    need(type(n) is int and n>=1 and type(extra) is bool,'window')
    invalid=-1
    for i,(d,*_) in enumerate(rows):
        if d.day==1 or (extra and (not i or rows[i-1][0].month!=d.month)):
            invalid=i
        yield i>=n-1 and i-n>=invalid


def coverage(rows,annual,january):
    need(rows==annual and january==[r for r in rows if r[0]<=date(2015,1,31)],'annual or January drift')
    counts=Counter(r[0].year for r in rows)
    need(all(counts[y]>=200 for y in range(2015,2022)),'incomplete')
    checks={}
    for extra in (False,True):
        for n in (1,2,6,21):
            allowed=[d for flag,(d,*_) in zip(valid(rows,n,extra),rows) if flag and d<LAST]
            checks[f'{int(extra)}:{n}']=[len(allowed),sum(d.year>=2019 for d in allowed)]
    return dict(n=len(rows),years=counts,first=str(rows[0][0]),last=str(rows[-1][0]),
                first_days=sum(d.day==1 for d,*_ in rows),
                weekend=sum(d.weekday()>=5 for d,*_ in rows),
                largest_gap=max((b[0]-a[0]).days for a,b in zip(rows,rows[1:])),
                usable=checks,series=digest(''.join(f'{d},{t:f},{m:f}\n' for d,t,m in rows).encode()))


def run():
    base=ROOT/'bank_01'
    need(not base.exists() and base.resolve()==base,'path')
    with (HERE/'bank_01.jsonl').open('x') as out:
        write(out,'START',code=pins('bank.py','test_bank.py','LIQUIDITY.md'),shape=SHAPE)
        try:
            proof=(HERE/'bank_shape_01.jsonl').read_bytes()
            need(digest(proof)==SHAPE,'schema receipt')
            old=json.loads(proof.splitlines()[-1])
            sample=(ROOT/'bank_shape_01/january.xml').read_bytes()
            need(old['event']=='PASS' and digest(sample)==old['sha'],'sample')
            january=parse(sample,FIRST,date(2015,1,31))
            base.mkdir()
            annual=[]
            for name,a,b in parts():
                write(out,'REQUEST',name=name,url=link(a,b))
                data=get(a,b)
                write(out,'BYTES',name=name,size=len(data),sha=digest(data))
                rows=parse(data,a,b)
                with (base/(name+'.xml')).open('xb') as f:
                    f.write(data)
                write(out,'CONFIRMED',name=name,n=len(rows))
                if name=='all':
                    full=rows
                else:
                    annual.extend(rows)
            write(out,'PASS',**coverage(full,annual,january))
        except BaseException as exc:
            write(out,'STOP',kind=type(exc).__name__,reason=str(exc)[:160])
            raise


if __name__=='__main__':
    run()
