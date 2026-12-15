"""S30-A. Single execution. No external files or network during tests."""
import datetime as dt
import hashlib
import html
import http.client
import json
import os
import pathlib
import re
import ssl
import sys
import time
import xml.etree.ElementTree as ET
import zlib
from collections import Counter

ROOT=pathlib.Path(__file__).resolve().parent
HOST='www.govinfo.gov'
LIMIT=4700000
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='milliseconds')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def routes():
    for i in range(365):
        date=dt.date(2015,1,1)+dt.timedelta(days=i)
        if date.weekday() < 5:
            name='FR-'+str(date)
            yield str(date),'M',f'/metadata/pkg/{name}/mods.xml'
            yield str(date),'F',f'/content/pkg/{name}/html/{name}-FrontMatter.htm'

def plan():
    rows=list(routes())
    assert len(rows)==len(set(rows))==522
    return ''.join(f'{d}\t{k}\thttps://{HOST}{u}\n' for d,k,u in rows).encode()

def save(name,b,mode='xb'):
    with open(ROOT/name,mode) as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())

def freeze():
    b=plan()
    save('plan.tsv',b)
    pins={f:sha((ROOT/f).read_bytes()) for f in
          ('plan.tsv','pilot.py','tests.py','tests.log','../S30_A_CARD.md','../S30_PILOT_PRE.md')}
    save('freeze.json',json.dumps(dict(at=now(),volume=80,first=1,last=251,
                                      sha256=pins),indent=2).encode())
    print(pins)

def log(**fields):
    save('network.jsonl',(json.dumps(dict(timeUTC=now(),**fields),
           ensure_ascii=False,separators=(',',':'))+'\n').encode(),'ab')

def accepted(code,mime,k):
    if code==404:
        return
    if code!=200 or mime not in (('application/xml','text/xml') if k=='M' else ('text/html',)):
        raise ValueError(f'STOP status={code} MIME={mime}')

def fetch(i,d,k,path):
    assert (d,k,path)==list(routes())[i]
    cap={'M':3145728,'F':524288}[k]
    log(step='request',i=i)
    conn=http.client.HTTPSConnection(HOST,timeout=22,context=ssl.create_default_context())
    try:
        conn.request('GET',path,headers={'Accept-Encoding':'identity','Connection':'close'})
        r=conn.getresponse()
        mime=r.getheader('Content-Type','').split(';')[0].strip().lower()
        log(step='headers',i=i,status=r.status,mime=mime)
        accepted(r.status,mime,k)
        if r.getheader('Content-Encoding','identity').lower()!='identity':
            raise ValueError('STOP unexpected encoding')
        length=r.getheader('Content-Length')
        if length and int(length)>cap:
            raise ValueError('STOP announced oversize')
        b=r.read(cap+1)
        if len(b)>cap or (length and len(b)!=int(length)):
            raise ValueError('STOP body size mismatch')
        log(step='response',i=i,n=len(b),sha=sha(b))
        return None if r.status==404 else b
    finally:
        conn.close()

def norm(x):
    return re.sub(r'[^a-z0-9]+','',x.lower())

def fingerprint(s):
    return sha(s.encode())[:24]

def parsemods(b):
    if re.search(br'<!ENTITY|<!DOCTYPE',b,re.I):
        raise ValueError('unsafe XML')
    root=ET.fromstring(b)
    if root.tag!='{http://www.loc.gov/mods/v3}mods':
        raise ValueError('unexpected root')
    for el in root.iter():
        el.tag=el.tag.split('}')[-1]
    result=[]
    for e in root.findall('./relatedItem[@type="constituent"]'):
        def text(key):
            return e.findtext(key) or ''
        def many(key):
            return tuple((v.text or '') for v in e.findall(key))
        f=text('identifier[@type="FR Doc No."]')
        x=text('extension/accessId')
        g=text('extension/frDocNumber')
        a=text('part/extent/start')
        z=text('part/extent/end')
        cl=text('extension/granuleClass')
        title=text('titleInfo/title')
        agencies=many('extension/agency')
        group=many('extension/tocSubject1')+many('extension/tocSubject2')
        doc=text('extension/tocDoc')
        flags=[]
        if not x or x!=f or (cl not in ('CONTENTS','AIDS') and x!=g):
            flags.append(['ID',f,g])
        if cl not in ('NOTICE','RULE','PRORULE','CONTENTS','AIDS'):
            flags.append(['class',cl])
        if re.search(r'correct|republi|reissu|amendment|extend|rescis',title,re.I):
            flags.append(['possible_revision'])
        result.append((x,cl,a,z,agencies,title,group,doc,flags))
    return dict(day=root.findtext('originInfo/dateIssued'),
                title=root.findtext('titleInfo/title') or '',
                ingest=root.findtext('extension/dateIngested'),
                change=root.findtext('recordInfo/recordChangeDate'),
                start=root.findtext('part/extent/start'),end=root.findtext('part/extent/end'),
                rows=result)

def parsefront(b):
    s=b.decode('utf-8')
    match=re.search(r'<pre\b[^>]*>(.*?)</pre>',s,re.S|re.I)
    if not match:
        raise ValueError('no PRE')
    s=html.unescape(re.sub('<[^>]+>','',match[1]))
    hdr=re.search(r'Federal Register Volume (\d+), Number (\d+) \(\w+, (\w+ \d+, 2015)\)',s)
    if not hdr:
        raise ValueError('no FR header')
    day=dt.datetime.strptime(hdr[3],'%B %d, %Y').date().isoformat()
    return dict(day=day,vol=int(hdr[1]),issue=int(hdr[2]),text=s)

def span(a,b):
    return a if a==b else a+'-'+b

def missing(start,end,rows):
    pages=set()
    for x,cl,a,z,*_ in rows:
        if a.isdigit() and z.isdigit():
            pages.update(range(int(a),int(z)+1))
    return sorted(set(range(int(start),int(end)+1))-pages)

def examine(d,m,h,seen):
    problems=[]
    out=[]
    header={k:v for k,v in m.items() if k!='rows'} if m else {}
    if m is None or h is None:
        problems.append(['missing_endpoint',m is None,h is None])
    if h:
        header.update({k:v for k,v in h.items() if k!='text'})
        if h['vol']!=80 or h['day']!=d:
            problems.append(['front_header'])
        if m and not re.search(r'Vol(?:ume|\.)?\s*80,?\s*(?:No\.?|Number|Issue)\s*'+str(h['issue'])+r'\b',m['title'],re.I):
            problems.append(['mods_header',m['title']])
    if m:
        if m['day']!=d or not m['rows']:
            problems.append(['mods_date_or_empty'])
        gaps=missing(m['start'],m['end'],m['rows'])
        if gaps:
            problems.append(['page_gaps',gaps])
        header['counts']=dict(Counter(row[1] for row in m['rows']))
    unresolved=[]
    blocks=[]
    if h:
        prior=[]
        body=h['text'].replace('–','-').replace('—','-')
        for n,line in enumerate(body.splitlines(),1):
            t=line.strip()
            if not t or t.startswith('[['):
                continue
            prior.append((n,t))
            if re.search(r'\b\d{1,5}(?:-\d{1,5})?\s*$',t):
                blocks.append([prior,[]])
                prior=[]
        if prior:
            unresolved.append(prior)
    for x,cl,a,z,ag,title,group,doc,flags in (m or {}).get('rows',[]):
        if x in seen:
            flags.append(['duplicate',seen[x]])
        seen.setdefault(x,d)
        matches=[]
        if cl not in ('CONTENTS','AIDS'):
            page=span(a,z)
            for block,ids in blocks:
                if not re.search(r'(?<![\d-])'+re.escape(page)+r'(?![\d-])',block[-1][1]):
                    continue
                area=norm(' '.join(t for _,t in block))
                exact=bool(norm(title) and norm(title) in area)
                short=bool(norm(doc) and norm(doc) in area)
                agency=bool(ag and any(norm(s) in area for s in ag if s))
                rub=all(norm(s) in area for s in group)
                item=[block[-1][0],int(exact),int(short),int(agency),int(rub)]
                matches.append(item)
                ids.append(x)
            if len(matches)!=1 or not all(matches[0][j] for j in (1,3,4)):
                flags.append(['review'])
        out.append([x,cl,a,z,[fingerprint(v) for v in ag],fingerprint(title),
                    [fingerprint(v) for v in group],fingerprint(doc),flags,matches])
    for block,ids in blocks:
        if len(ids)!=1:
            unresolved.append(block)
    if unresolved:
        problems.append(['front_blocks',[[b[0][0],b[-1][0],fingerprint(str(b))] for b in unresolved]])
    if h:
        header['linecount']=len(h['text'].splitlines())
    return dict(meta=header,rows=out,problems=problems)

def main():
    frozen=json.loads((ROOT/'freeze.json').read_text())
    assert (ROOT/'plan.tsv').read_bytes()==plan()
    for p,digest in frozen['sha256'].items():
        assert sha((ROOT/p).read_bytes())==digest
    save('network.jsonl',b'')
    seen={}
    last=None
    previous=None
    totals=Counter()
    try:
        for i,(d,k,path) in enumerate(routes()):
            if sum(p.stat().st_size for p in ROOT.iterdir())>LIMIT:
                raise ValueError('STOP local storage guard')
            if last:
                time.sleep(max(0,last+2.10-time.monotonic()))
            b=fetch(i,d,k,path)
            last=time.monotonic()
            if k=='M':
                m=parsemods(b) if b is not None else None
                continue
            h=parsefront(b) if b is not None else None
            report=examine(d,m,h,seen)
            issue=(h or {}).get('issue')
            if h:
                totals[d[:7]]+=1
                if issue!=(previous or 0)+1:
                    report['problems'].append(['issue_sequence',previous,issue])
                previous=issue
            body=zlib.compress(json.dumps(report,separators=(',',':')).encode(),9)
            if len(body)>140000:
                raise ValueError('STOP oversized audit')
            save(d+'.json.z',body)
            log(step='check',date=d,issue=issue,rows=len(report['rows']),
                exceptions=len(report['problems']),sha=sha(body))
            print(d,issue,len(report['rows']),flush=True)
        log(step='complete',last=previous,monthly=totals)
    except BaseException as e:
        log(step='STOP',i=i,date=d,kind=k,reason=type(e).__name__+' '+str(e)[:190],monthly=totals)
        raise

if __name__=='__main__':
    if sys.argv[1:]==['freeze']:
        freeze()
    elif sys.argv[1:]==['run']:
        main()
