"""Bounded offline-first inventory of government curve grid values, no trade outcomes."""
from collections import Counter
from datetime import date
from decimal import Decimal
from fractions import Fraction
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET

from bank_shape import HERE, ROOT, need, digest, write, NoRedirect
from deposit_shape import SOAP, NS, SERVICE

FIRST=date(2015,1,1)
LAST=date(2021,12,24)
METHOD='zcyc_paramsXML'
T=('0_25','0_5','0_75','1_0','2_0','3_0','5_0','7_0','10_0','15_0','20_0','30_0')
FIELDS=['v_'+t for t in T]
LIMIT=4_000_000


def ranges():
    yield 'all',FIRST,LAST
    for y in range(2015,2022):
        yield str(y),date(y,1,1),min(LAST,date(y,12,31))


def request(a,b):
    need(type(a) is type(b) is date and FIRST<=a<=b<=LAST,'scope')
    body=(f'<?xml version="1.0" encoding="utf-8"?>'
          f'<soap:Envelope xmlns:soap="{SOAP}"><soap:Body><{METHOD} xmlns="{NS}">'
          f'<OnDate>{a}T00:00:00</OnDate><ToDate>{b}T00:00:00</ToDate>'
          f'</{METHOD}></soap:Body></soap:Envelope>').encode()
    return Request(SERVICE,data=body,headers={'Content-Type':'text/xml; charset=utf-8',
        'SOAPAction':'"'+NS+METHOD+'"','User-Agent':'ResearchSourceCoverage/1.0'})


def parse(text,a,b):
    request(a,b)
    need(0<len(text)<=LIMIT and b'<!' not in text and b'\x00' not in text,'bounded XML')
    tree=ET.fromstring(text)
    need(tree.tag==f'{{{SOAP}}}Envelope','SOAP')
    nodes=tree.findall(f'{{{SOAP}}}Body/{{{NS}}}{METHOD}Response/{{{NS}}}{METHOD}Result')
    need(len(nodes)==1 and len(nodes[0])==1,'body')
    table=nodes[0][0]
    tag=lambda e:e.tag.split('}')[-1]
    need(tag(table)=='zcyc_params' and len(table)>0,'dataset')
    result={}
    for node in table:
        cols={tag(k):k.text for k in node}
        need(tag(node)=='ZCYC' and len(cols)==len(node) and all(not len(t) for t in node)
             and 'D0' in cols and set(cols)<=set(FIELDS+['D0']),'schema')
        stamp=cols['D0']
        need(stamp[10:] in ('T00:00:00+03:00','T00:00:00','T00:00:00Z'),'midnight')
        day=date.fromisoformat(stamp[:10])
        need(a<=day<=b and day not in result,'day')
        row=tuple(Decimal(cols[k]) if cols.get(k) else None for k in FIELDS)
        need(all(v is None or v.is_finite() for v in row),'number')
        result[day]=row
    return result


def factors(row):
    x,y,z=(row[i] for i in (0,4,8))
    if None in (x,y,z):
        return None
    x,y,z=map(Fraction,(x,y,z))
    # (2 - 1/4) / (10 - 1/4) = 7/39.
    slope=z-x
    bend=y-x-slope*7/39
    need(x+slope==z and x+bend+slope*7/39==y,'invertible')
    return x,slope,bend


def coverage(rows):
    missing=Counter()
    pairs=Counter()
    earlier=None
    for day,row in sorted(rows.items()):
        missing.update(k for k,v in zip(FIELDS,row) if v is None)
        current=factors(row)
        if current is not None and earlier is not None:
            code=''.join('+' if r>p else '-' if r<p else '0' for p,r in zip(earlier,current))
            pairs[code]+=1
        earlier=current
    return dict(n=len(rows),first=str(min(rows)),last=str(max(rows)),missing=missing,
                complete=sum(None not in r for r in rows.values()),directions=pairs,
                duplicates=len(rows)-len(set(rows.values())))


def run():
    base=ROOT/'curve_01'
    need(not base.exists() and base.resolve()==base,'path')
    names=['CURVE.md','curve_range.py','test_curve_range.py','cbr_fx.py','bank_shape.py','deposit_shape.py']
    pins={n:digest((HERE/n).read_bytes()) for n in names}
    with (HERE/'curve_01.jsonl').open('x') as out:
        write(out,'START',code=pins,service=SERVICE,method=METHOD,fields=FIELDS)
        try:
            base.mkdir()
            blocks={}
            for name,a,b in ranges():
                req=request(a,b)
                write(out,'QUERY',name=name,lo=str(a),hi=str(b),sha=digest(req.data))
                with build_opener(NoRedirect).open(req,timeout=30) as f:
                    need(f.geturl()==SERVICE and f.status==200,'route')
                    raw=f.read(LIMIT+1)
                write(out,'BYTES',name=name,size=len(raw),sha=digest(raw))
                rows=parse(raw,a,b)
                with (base/(name+'.xml')).open('xb') as f:
                    f.write(raw)
                if name=='all':
                    full=rows
                else:
                    need(not set(rows)&set(blocks),'overlap')
                    blocks.update(rows)
                write(out,'CHECKED',name=name,**coverage(rows))
            need(full==blocks and full,'annual')
            need(all(digest((HERE/key).read_bytes())==v for key,v in pins.items()),'source drift')
            write(out,'PASS',**coverage(full))
        except BaseException as e:
            write(out,'STOP',reason=repr(e)[:160])
            raise


if __name__=='__main__':
    run()
