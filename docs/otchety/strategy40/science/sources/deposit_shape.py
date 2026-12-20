"""One source-only schema check. Never a trading input."""
from collections import Counter
from datetime import date
import re
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET

from cbr_fx import HERE, MAX, NoRedirect, need
from bank_shape import digest, write

SERVICE='https://www.cbr.ru/secinfo/secinfo.asmx'
ACTION='ItogiDepoAuctXML'
NS='http://web.cbr.ru/'
SOAP='http://schemas.xmlsoap.org/soap/envelope/'
START=date(2019,1,1)
END=date(2019,1,31)
NAMES=set(('DateENT DepoTerm CutRate AverRate KOTotal RegionTotal MinRate MaxRate '
           'PredlVolume MaxVolume PrivlVolume Comment').split())
XSD='56567cc00d5f4d61e1e2bbd1f87720b49c3d43b6958f55f59b6ffa5b38426cea'


def request():
    body=(f'<?xml version="1.0" encoding="utf-8"?>'
          f'<soap:Envelope xmlns:soap="{SOAP}"><soap:Body><{ACTION} xmlns="{NS}">'
          f'<OnDate>{START}T00:00:00</OnDate><ToDate>{END}T00:00:00</ToDate>'
          f'</{ACTION}></soap:Body></soap:Envelope>').encode()
    return Request(SERVICE,data=body,headers={'Content-Type':'text/xml; charset=utf-8',
        'SOAPAction':'"'+NS+ACTION+'"','User-Agent':'ResearchSourceCoverage/1.0'})


def shape(raw):
    need(0<len(raw)<=MAX and b'<!' not in raw and b'\x00' not in raw,'XML')
    tree=ET.fromstring(raw)
    need(tree.tag==f'{{{SOAP}}}Envelope','envelope')
    path=f'{{{SOAP}}}Body/{{{NS}}}{ACTION}Response/{{{NS}}}{ACTION}Result'
    result,=tree.findall(path)
    body,=list(result)
    name=lambda e:e.tag.split('}')[-1]
    need(name(body)=='ItogiDepoAuct','schema')
    rows=Counter()
    for rec in body:
        fields=list(map(name,rec))
        need(name(rec)=='Idp' and set(fields)<=NAMES and len(set(fields))==len(fields)
             and 'DateENT' in fields and all(len(e)==0 for e in rec),'columns')
        stamp=rec[fields.index('DateENT')].text
        need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T00:00:00([+-]\d\d:\d\d|Z)?',stamp or ''),'day')
        d=date.fromisoformat(stamp[:10])
        need(START<=d<=END,'outside')
        rows.update(fields)
    need(rows['DateENT']>0,'empty')
    return dict(counts=dict(rows),sha=digest(raw),size=len(raw))


def run():
    with (HERE/'deposit_shape_01.jsonl').open('x') as out:
        names=('deposit_shape.py','test_deposit_shape.py','DEPOSIT.md','cbr_fx.py','bank_shape.py')
        code={f:digest((HERE/f).read_bytes()) for f in names}
        req=request()
        write(out,'START',code=code,first=str(START),last=str(END),owner='CBR',xsd=XSD,
              scope='metadata',service=SERVICE,action=ACTION,query=digest(req.data))
        try:
            with build_opener(NoRedirect).open(req,timeout=30) as f:
                need(f.status==200 and f.geturl()==SERVICE,'route')
                data=shape(f.read(MAX+1))
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,status=getattr(e,'code',None))
            raise
        write(out,'PASS',**data)
        print(data)


if __name__=='__main__':
    run()
