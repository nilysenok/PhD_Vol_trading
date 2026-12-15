"""Only the 16 confirmed SHA-256 slots from S13-M. No request outside them."""
import csv
import hashlib
from pathlib import Path
import re
import time
import requests
import pymupdf
from S13_metadata import MONTH, DATE

FIELDS='slot sha status pdf_title title quar date next_release survey_dates wti uncertainty revision'.split()
def matches(expr, st):
    return '|'.join(dict.fromkeys(m[0] for m in re.finditer(expr,st,re.I)))

def read(content, row):
    with pymupdf.open(stream=content,filetype="pdf") as doc:
        page=doc[0]
        def norm(t):
            return ' '.join(t.replace('\xad','').replace('\u00a0',' ').split())
        tab=norm(page.get_text(sort=False))
        head=norm(page.get_text(clip=pymupdf.Rect(0,0,page.rect.width,page.rect.height*.36)))
        row['pdf_title']=matches(r'Dallas Fed Energy Survey(?:[, ]+(?:First|Second|Third|Fourth) Quarter[, ]*20\d\d)?',norm(doc.metadata.get('title','') or ''))
        row['title']=matches(r'Dallas Fed Energy Survey',tab)
        row['quar']=matches(r'(?:First|Second|Third|Fourth)[ -]quarter(?:[, ]+20\d\d)?',head)
        row['date']=matches(MONTH+r' +\d{1,2},? +20\d\d',head)
        if not row['date'] or not row['title'] or not re.fullmatch(MONTH+r' +\d{1,2},? +201[4-9]',row['date'],re.I):
            row['status']='ambiguous'
            return
        body=[norm(p.get_text(sort=False)) for p in doc]
        for key,pattern in {
            'next_release':r'(?:next release|released on|release date)[: ]+(?:\w+,? )?'+DATE+r'(?:,? (?:at )?\d{1,2}(?::\d\d)? [ap]\.m\.(?: [EC][SD]?T)?)?',
            'survey_dates':r'(?:collected|received|conducted|responded|responses|surveyed) (?:from |during |between )?'+MONTH+r' +\d{1,2}(?:,? +20\d\d)?(?: *[–—-] *| (?:to|and|through) )(?:'+MONTH+r' +)?\d{1,2}(?:,? +20\d\d)?',
        }.items():
            row[key]='|'.join(f'{i}={m[0]}' for i,p in enumerate(body,1) for m in re.finditer(pattern,p,re.I))
        for key,pattern in {'wti':r'\bWTI\b|West Texas Intermediate',
                            'uncertainty':r'uncertaint(y|ies)',
                            'revision':r'\b(correct(ed|ion|ions)|revis(ed|ion|ions)|reissued|errata)\b'}.items():
            row[key]='|'.join(str(i) for i,p in enumerate(body,1) if re.search(pattern,p,re.I))
        row['status']='dated'
def main(audit):
    with Path('S13_inventory.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['sha']]
    assert len(rows)==16
    with Path('S13_headers.csv').open('x') as out:
        writer=csv.DictWriter(out,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        for source in rows:
            y,q=source['slot'].split('Q')
            c=y[-2:]+'0'+q
            assert y in ('2016','2017','2018','2019') and q in ('1','2','3','4')
            url=f'https://www.dallasfed.org/-/media/Documents/research/surveys/des/{y}/{c}/des{c}.pdf'
            assert source['url']==url
            with requests.get(url,timeout=22,allow_redirects=False) as r:
                if r.status_code!=200:
                    raise RuntimeError((url,r.status_code))
                digest=hashlib.sha256(r.content).hexdigest()
                row=dict(slot=source['slot'],sha=digest,status='hash_changed')
                if digest==source['sha']:
                    read(r.content,row)
                    audit(source["slot"],r.content)
                writer.writerow(row)
                out.flush()
                print(row['slot'],row['status'],row.get('date'))
            time.sleep(1)
if __name__=='__main__':
    raise SystemExit('Single coordinated session only')
