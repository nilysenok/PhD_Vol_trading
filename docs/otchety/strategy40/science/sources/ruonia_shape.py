"""One source-only schema check. Never a trading input."""
from collections import Counter
from datetime import date
import re
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET

from cbr_fx import HERE, MAX, NoRedirect, need
from bank_shape import digest, write

SERVICE='https://www.cbr.ru/DailyInfoWebServ/DailyInfo.asmx'
ACTION='RuoniaXML'
NS='http://web.cbr.ru/'
SOAP='http://schemas.xmlsoap.org/soap/envelope/'
START=date(2019,1,1)
END=date(2019,1,31)
NAMES={'D0','ruo','vol','DateUpdate'}
XSD='3ed768f04fa1000efd1d93dd819e71965694b1ad4ef5df541369204034384f1f'


def request():
    body=(f'<?xml version="1.0" encoding="utf-8"?>'
          f'<soap:Envelope xmlns:soap="{SOAP}"><soap:Body><{ACTION} xmlns="{NS}">'
          f'<fromDate>{START}T00:00:00</fromDate><ToDate>{END}T00:00:00</ToDate>'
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
    need(name(body)=='Ruonia','schema')
    rows=Counter()
    for rec in body:
        fields=list(map(name,rec))
        need(name(rec)=='ro' and set(fields)<=NAMES and len(set(fields))==len(fields)
             and 'D0' in fields and all(len(e)==0 for e in rec),'columns')
        stamp=rec[fields.index('D0')].text
        need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T00:00:00([+-]\d\d:\d\d|Z)?',stamp or ''),'day')
        d=date.fromisoformat(stamp[:10])
        need(START<=d<=END,'outside')
        if 'DateUpdate' in fields:
            value=rec[fields.index('DateUpdate')].text
            need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d\d:\d\d:\d\d(?:\.\d+)?([+-]\d\d:\d\d|Z)?',value or ''),'updated')
            need(d<=date.fromisoformat(value[:10])<=date(2021,12,30),'publication')
        rows.update(fields)
    need(rows['D0']>0,'empty')
    return dict(counts=dict(rows),sha=digest(raw),size=len(raw))


def run():
    with (HERE/'ruonia_shape_01.jsonl').open('x') as out:
        names=('ruonia_shape.py','test_ruonia_shape.py','RUONIA.md','cbr_fx.py','bank_shape.py')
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
