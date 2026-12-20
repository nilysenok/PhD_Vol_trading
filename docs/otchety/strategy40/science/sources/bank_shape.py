"""January 2015 only. Pin the source and inspect names without printing values."""
from collections import Counter
from datetime import date, datetime, timezone
from hashlib import sha256
import json
import os
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET

from cbr_fx import FIRST, LAST, HERE, ROOT, need, NoRedirect, MAX


def link(a,b):
    need(type(a) is date and type(b) is date and FIRST<=a<=b<=LAST,'scope')
    return f'https://www.cbr.ru/scripts/XML_ostat.asp?date_req1={a:%d/%m/%Y}&date_req2={b:%d/%m/%Y}'


def get(a,b):
    addr=link(a,b)
    with build_opener(NoRedirect).open(Request(addr,headers={'Accept':'text/xml, application/xml'}),timeout=30) as f:
        need(f.geturl()==addr and f.status==200,'route')
        data=f.read(MAX+1)
    need(0<len(data)<=MAX and b'<!' not in data and b'\x00' not in data,'unexpected XML')
    return data


def write(out,event,**kwargs):
    print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),calls=0,
                          return_tests=0,**kwargs),sort_keys=True),file=out,flush=True)
    os.fsync(out.fileno())


def digest(data):
    return sha256(data).hexdigest()


def pins(*names):
    return {p:digest((HERE/p).read_bytes()) for p in ('BANK_METHOD.md','cbr_fx.py','bank_shape.py',*names)}


def run():
    base=ROOT/'bank_shape_01'
    need(not base.exists() and base.resolve()==base,'path')
    to=date(2015,1,31)
    with (HERE/'bank_shape_01.jsonl').open('x') as out:
        write(out,'START',code=pins(),url=link(FIRST,to))
        try:
            raw=get(FIRST,to)
            root=ET.fromstring(raw)
            layout=Counter((x.tag,tuple(sorted(x.attrib))) for x in root.iter())
            need(len(layout)<=25 and 'html' not in root.tag.lower(),'shape')
            base.mkdir()
            with (base/'january.xml').open('xb') as f:
                f.write(raw)
            write(out,'PASS',sha=digest(raw),size=len(raw),shape=[(*k,v) for k,v in layout.items()])
        except BaseException as exc:
            write(out,'STOP',kind=type(exc).__name__,reason=str(exc)[:180])
            raise


if __name__=='__main__':
    run()
