"""Static MSCI archival documents only. No raw content written; no redirect following."""
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, Request
from urllib.error import HTTPError,URLError
from datetime import datetime,timezone
from hashlib import sha256
from io import BytesIO
from pypdf import PdfReader
import re, json, time, sys

base=Path('../../sources')
keys=re.findall(r'\((https://app2\.msci\.com/webapp/index_ann/DocGet\?format=html&lang=en&pub_key=[%a-zA-Z0-9]+)\)',(base/'S20_PRE.md').read_text())
assert len(keys)==len(set(keys))==4
links={f'{y}-{m:02d}-{code}':f'https://www.msci.com/eqb/gimi/{family}/MSCI_{label}{y%100:02d}_{code}PublicList.pdf'
       for y in range(2014,2020) for m,label in [(2,'Feb'),(5,'May'),(8,'Aug'),(11,'Nov')]
       for code,family in [('ST','stdindex'),('SC','smallcap')]}
links.update({f'2019-msg-{i+1}':x for i,x in enumerate(keys)})
assert len(links)==52
class Fixed(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None
opener=build_opener(Fixed())
def get(k):
    u=links[k]
    r=dict(id=k,url=u,access=datetime.now(timezone.utc).isoformat())
    try:
        with opener.open(Request(u),timeout=20) as f:
            r.update(status=f.status,mime=f.headers.get_content_type(),url2=f.geturl())
            if r['status']==200 and r['url2']==u:
                b=f.read(8*1024*1024)
                if len(b)>=8*1024*1024:raise ValueError('oversize')
                r.update(sha=sha256(b).hexdigest(),size=len(b))
                return r,b
    except HTTPError as e:
        r.update(status=e.code,location=e.headers.get('Location'))
    except (TimeoutError,URLError,OSError) as e:
        r.update(status=0,error=str(e))
    return r,b''
def extract(b):
    doc=PdfReader(BytesIO(b))
    pages=[]
    for page in doc.pages:
        pieces=[]
        def visit(t,c,m,font,size):
            if t.strip():
                x=m[4]*c[0]+m[5]*c[2]+c[4]
                y=m[4]*c[1]+m[5]*c[3]+c[5]
                pieces.append((round(x,2),round(y,2),t.rstrip()))
        page.extract_text(visitor_text=visit)
        pages.append(sorted(pieces,key=lambda p:(-p[1],p[0])))
    return pages
def probe(k):
    r,b=get(k)
    with open('probe_'+k+'.json','x') as f:
        json.dump(r,f,indent=2)
    print(r)
    if b.startswith(b'%PDF'):
        pp=extract(b)
        print('pages',len(pp),'headers',pp[0][:12])
        for page,p in enumerate(pp,1):
            for i,(x,y,t) in enumerate(p):
                if re.search('RUSSIA|ARTGO',t,re.I):
                    print(page,i,p[max(0,i-1):i+8])

def group(points):
    out=[]
    for x,y,t in points:
        if not out or abs(y-out[-1][0])>1.3:out.append((y,[]))
        out[-1][1].append((x,t))
    return [(y,sorted(row)) for y,row in out]

def test():
    assert len({k[:7] for k in links if 'msg' not in k})==24
    assert len([u for u in links.values() if 'SCPublicList' in u])==24
    assert len([u for u in links.values() if 'STPublicList' in u])==24
    assert all(re.fullmatch(r'https://www\.msci\.com/eqb/gimi/(?:stdindex|smallcap)/MSCI_(?:Feb|May|Aug|Nov)1[4-9]_(?:ST|SC)PublicList\.pdf',u)
               for k,u in links.items() if not 'msg' in k)
    assert group([(210,420,'B'),(44,419.9,'A'),(40,400,'C')])==[(420,[(44,'A'),(210,'B')]),(400,[(40,'C')])]
    assert Fixed().redirect_request('https://example.net') is None
def notice(b):
    from html import unescape
    text=b.decode('utf-8','replace')
    text=re.sub(r'(?is)<(script|style)\b[^>]*>.*?</\1>','',text)
    text=' '.join(unescape(re.sub(r'(?s)<[^>]+>',' ',text)).split())
    stamp=r'(?i)\b(?:[A-Z]{3,9}\s+\d\d?,?\s+2019|\d\d?\s+[A-Z]{3,9}\s+2019|2019[-/.]\d\d[-/.]\d\d)(?:(?![A-Z]{3,9}\s+\d\d?,?\s+2019).){0,25}?\d\d?:\d\d(?::\d\d)?\s*(?:GMT|UTC|CET|CEST)'
    rows={'timestamps':re.findall(stamp,text)}
    for term in ('ARTGO','public lists','public list','announced','available','posted','cancel'):
        hits=[m for m in re.finditer(r'(?i)\b'+term,text)]
        if hits:
            hit=hits[0]
            rows[term]=text[max(0,hit.start()-20):hit.end()+30]
    return rows
def series(path, ids, parser):
    with open(path,'x') as out:
        for i,k in enumerate(ids):
            if i:time.sleep(1.0)
            r,b=get(k)
            print(k,r.get('status'),r.get('size'),flush=True)
            out.write(json.dumps(r)+'\n');out.flush()
            if r.get('status') in (401,403,407,429): raise RuntimeError('explicit rejection avoided, stop')
            if not b:continue
            if 'msg' in k and r['mime']=='text/html':details=notice(b)
            elif b.startswith(b'%PDF'):details=parser(extract(b),k)
            else:
                print('unavailable document',k,r['mime'],flush=True)
                continue
            out.write(json.dumps(dict(id=k,metadata=details))+'\n');out.flush()
def meta(pages,k):
    rows=[(page,y,' '.join(text for _,text in v)) for page,data in enumerate(pages,1) for y,v in group(data)]
    hdr=[t.strip() for p,y,t in rows if p==1][:5]
    hits=[(i,p,t) for i,(p,y,t) in enumerate(rows) if 'RUSSIA' in t.upper()]
    summaries=[]
    sections=[]
    for i,p,t in hits:
        m=re.fullmatch(r'\s*RUSSIA\s*(\d+)\s+(\d+)\s*',t,re.I)
        if m:summaries.append([p,int(m[1]),int(m[2])]);continue
        sec={'page':p,'header':t.strip(),'rows':[]}
        sections.append(sec)
        if i+1>=len(rows) or not re.search(r'additions\s+deletions',rows[i+1][-1],re.I):
            sec['unknown']=True;continue
        ref=rows[i+1][-1]
        a=ref.lower().index('additions');d=ref.lower().index('deletions')
        sec['columns']=(a,d)
        for pp,y,text in rows[i+2:i+23]:
            if pp!=p or text.strip().startswith(('MSCI ','Page ','END ','©','www.','Copyright')):break
            sec['rows'].append((round(y,2),text[a:d].strip(),text[d:].strip()))
    return dict(pages=len(pages),headers=hdr,summary=summaries,sections=sections,
                artgo=[p for p,y,t in rows if 'ARTGO' in t] if k=='2019-11-ST' else [])
