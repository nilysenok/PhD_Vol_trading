"""Only coverage of RUONIA. No calendar matching against securities."""
from collections import Counter
from datetime import date
import json
import re
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET
import ruonia_shape as spec
from cbr_fx import HERE, ROOT, FIRST, LAST, parts, MAX, NoRedirect, need
from bank_shape import digest, write

SHAPE='651821440371d05182870403a73fdf519f842d6da88c8ed5ff46ad7a12e24d45'
CUTOFF=date(2021,12,24)


def query(a,b):
    need(type(a) is date and type(b) is date and FIRST<=a<=b<=CUTOFF,'scope')
    r=spec.request()
    body=r.data.replace(str(spec.START).encode(),str(a).encode()).replace(str(spec.END).encode(),str(b).encode())
    fields=list(ET.fromstring(body)[0][0])
    need([v.text for v in fields]==[str(t)+'T00:00:00' for t in (a,b)],'boundary')
    return Request(spec.SERVICE,data=body,headers=r.headers)


def parse(raw,a,b):
    need(0<len(raw)<=MAX and b'<!' not in raw and b'\x00' not in raw,'XML')
    xml=ET.fromstring(raw)
    need(xml.tag==f'{{{spec.SOAP}}}Envelope','envelope')
    body,=xml.findall(f'{{{spec.SOAP}}}Body/{{{spec.NS}}}{spec.ACTION}Response/{{{spec.NS}}}{spec.ACTION}Result')
    block,=list(body)
    tag=lambda e:e.tag.split('}')[-1]
    need(tag(block)=='Ruonia','schema')
    rows=[]
    for rec in block:
        f={tag(v):v.text or '' for v in rec}
        need(tag(rec)=='ro' and set(f)<=spec.NAMES and len(rec)==len(f)
             and all(len(e)==0 for e in rec) and 'D0' in f,'columns')
        stamp=f['D0']
        need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T00:00:00([+-]\d\d:\d\d|Z)?',stamp),'timestamp')
        d=date.fromisoformat(stamp[:10])
        need(FIRST<=a<=d<=b<=CUTOFF,'outside')
        if 'DateUpdate' in f:
            publication(f['DateUpdate'],d)
        rows.append((d,tuple(sorted(f.items()))))
    return sorted(rows)


def publication(raw,day):
    from datetime import datetime
    if not raw:
        return None
    d=datetime.fromisoformat(raw.replace('Z','+00:00'))
    need(day<=d.date()<=LAST,'publication day')
    return d


def coverage(all_rows,annual):
    from decimal import Decimal
    need(all_rows==annual and len(all_rows)>0,'inconsistent')
    need(sum(d.year==2019 and d.month==1 for d,x in all_rows)==17,'January')
    times,delays,missing,days,published,eligible,zeros=map(lambda _:Counter(),range(7))
    days.update(d for d,_ in all_rows)
    for d,entry in all_rows:
        r=dict(entry)
        for k in ('ruo','vol','DateUpdate'):
            if not r.get(k):
                missing[k]+=1
        when=publication(r.get('DateUpdate'),d)
        values={k:Decimal(r[k]) for k in ('ruo','vol') if r.get(k)}
        need(all(v.is_finite() and v>=0 for v in values.values()),'numerical domain')
        zeros.update(k for k,v in values.items() if not v)
        if when:
            day=when.date()
            published[day]+=1
            delays[(day-d).days]+=1
            times[when.timetz().isoformat()]+=1
            if len(values)==2 and min(values.values())>0 and days[d]==1 and day<LAST:
                eligible[day]+=1
    return dict(n=len(all_rows),dates=len(days),duplicates=len(all_rows)-len(days),
                missing=missing,zero=zeros,delays=delays,times=times,
                years=Counter(d.year for d,_ in all_rows),publications=len(published),
                same_issue=sum(v>1 for v in published.values()),
                usable=Counter(d.year for d in eligible if published[d]==1))


def run():
    base=ROOT/'ruonia_01'
    need(not base.exists() and base.resolve()==base,'path')
    files=('ruonia_range.py','test_ruonia_range.py','RUONIA_RANGE.md','ruonia_shape.py',
           'test_ruonia_shape.py','RUONIA.md','cbr_fx.py','bank_shape.py')
    code={n:digest((HERE/n).read_bytes()) for n in files}
    with (HERE/'ruonia_01.jsonl').open('x') as out:
        write(out,'START',code=code,shape=SHAPE,service=spec.SERVICE,action=spec.ACTION)
        try:
            proof=(HERE/'ruonia_shape_01.jsonl').read_bytes()
            need(digest(proof)==SHAPE and json.loads(proof.splitlines()[-1])['event']=='PASS','shape')
            base.mkdir()
            annual=[]
            for name,a,b in parts():
                b=min(b,CUTOFF)
                req=query(a,b)
                write(out,'REQUEST',first=str(a),last=str(b),sha=digest(req.data))
                with build_opener(NoRedirect).open(req,timeout=30) as f:
                    need(f.status==200 and f.geturl()==spec.SERVICE,'endpoint')
                    raw=f.read(MAX+1)
                write(out,'BYTES',sha=digest(raw),size=len(raw))
                rows=parse(raw,a,b)
                with (base/(name+'.xml')).open('xb') as data:
                    data.write(raw)
                write(out,'CHECKED',file=name,n=len(rows))
                if name=='all':
                    all_rows=rows
                else:
                    annual.extend(rows)
            result=coverage(all_rows,annual)
            write(out,'PASS',**result)
            print(result)
        except BaseException as e:
            write(out,'STOP',kind=type(e).__name__,status=getattr(e,'code',None),reason=str(e)[:100])
            raise


if __name__=='__main__':
    run()
