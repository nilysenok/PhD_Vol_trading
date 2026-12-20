"""Only coverage of CBR deposit tenders. No calendar matching against securities."""
from collections import Counter
from datetime import date
import json
import re
from urllib.request import build_opener, Request
from xml.etree import ElementTree as ET
import deposit_shape as spec
from cbr_fx import HERE, ROOT, FIRST, LAST, parts, MAX, NoRedirect, need
from bank_shape import digest, write

SHAPE='b3252eac2bccd8b6eb41b95ed86a8b6aa219c80e99fa8cbd9099a9dd4465978e'


def query(a,b):
    need(type(a) is date and type(b) is date and FIRST<=a<=b<=LAST,'scope')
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
    need(tag(block)=='ItogiDepoAuct','schema')
    rows=[]
    for rec in block:
        f={tag(v):v.text or '' for v in rec}
        need(tag(rec)=='Idp' and set(f)<=spec.NAMES and len(rec)==len(f)
             and all(len(e)==0 for e in rec) and 'DateENT' in f,'columns')
        stamp=f['DateENT']
        need(re.fullmatch(r'\d{4}-\d{2}-\d{2}T00:00:00([+-]\d\d:\d\d|Z)?',stamp),'timestamp')
        d=date.fromisoformat(stamp[:10])
        need(FIRST<=a<=d<=b<=LAST,'outside')
        rows.append((d,tuple(sorted(f.items()))))
    return sorted(rows)


def coverage(all_rows,annual):
    need(all_rows==annual and len(all_rows)>0,'inconsistent')
    need(sum(d.year==2019 and d.month==1 for d,x in all_rows)==4,'January')
    terms={}
    for d,entry in all_rows:
        r=dict(entry)
        term=r.get('DepoTerm') or 'EMPTY'
        need(len(term)<=70 and not any(ord(c)<32 for c in term),'term')
        key=terms.setdefault(term,dict(n=0,years=Counter(),complete=0,limit=0,comment=0))
        key['n']+=1
        key['years'][d.year]+=1
        key['complete']+=int(all(r.get(t) for t in ('PredlVolume','PrivlVolume','MaxVolume')))
        key['limit']+=int(bool(r.get('MaxVolume')))
        key['comment']+=int(bool(r.get('Comment','').strip()))
    return dict(n=len(all_rows),dates=len(set(d for d,_ in all_rows)),
                years=Counter(d.year for d,_ in all_rows),terms=terms,
                duplicates=len(all_rows)-len(set(all_rows)))


def run():
    base=ROOT/'deposit_01'
    need(not base.exists() and base.resolve()==base,'path')
    files=('deposit_range.py','test_deposit_range.py','DEPOSIT_RANGE.md','deposit_shape.py',
           'test_deposit_shape.py','DEPOSIT.md','cbr_fx.py','bank_shape.py')
    code={n:digest((HERE/n).read_bytes()) for n in files}
    with (HERE/'deposit_01.jsonl').open('x') as out:
        write(out,'START',code=code,shape=SHAPE,service=spec.SERVICE,action=spec.ACTION)
        try:
            proof=(HERE/'deposit_shape_01.jsonl').read_bytes()
            need(digest(proof)==SHAPE and json.loads(proof.splitlines()[-1])['event']=='PASS','shape')
            base.mkdir()
            annual=[]
            for name,a,b in parts():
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
