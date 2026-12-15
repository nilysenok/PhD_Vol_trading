"""S13-M. Run once from this directory. Writes a new file, never overwrites."""
import csv
import hashlib
from pathlib import Path
import re
import time
import requests
import pymupdf

MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
         r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
DATE = MONTH + r" +\d{1,2}(?: *,? +20[12]\d)?"
SLOTS = [(y,q) for y in range(2019,2013,-1) for q in range(4,0,-1)]
COLS = "slot url status sha pages created modified title quarter date fieldwork next_release wti outlook revision".split()

def parse(raw, row, y, q):
    row['sha'] = hashlib.sha256(raw).hexdigest()
    with pymupdf.open(stream=raw, filetype='pdf') as pdf:
        row.update(pages=len(pdf), created=pdf.metadata['creationDate'], modified=pdf.metadata['modDate'])
        def compact(page):
            return ' '.join(page.get_text(sort=True).split())
        title = compact(pdf[0])[:600]
        m = re.search('Dallas Fed Energy Survey',title,re.I)
        if not m:
            row.update(status="title_unconfirmed")
            return
        row.update(title=m[0])
        date = re.search(r'\b'+MONTH+r' +\d{1,2},? +20\d\d\b', title, re.I)
        if not date:
            row.update(status="date_unconfirmed")
            return
        row.update(date=date[0])
        yr = int(date[0][-4:])
        if not 2014 <= yr <= 2019 or yr not in (y,y+1):
            row.update(status="year_mismatch")
            return
        match = re.search(['First','Second','Third','Fourth'][q-1] + r' Quarter[, ]*' + str(y),title,re.I)
        if not match:
            row.update(status="quarter_unconfirmed")
            return
        row['quarter'] = match[0]
        pages = [compact(p) for p in pdf]
        for key, pattern in {
            'fieldwork': r'(?:collected|received|conducted|responded|responses|surveyed) (?:from |during |between )?'+MONTH+r' +\d{1,2}(?:,? +20\d\d)?(?: *[–—-] *| (?:to|and|through) )(?:'+MONTH+r' +)?\d{1,2}(?:,? +20\d\d)?',
            'next_release':r'(?:next release|released on|release date)[: ]+(?:\w+,? )?'+DATE+r'(?:,? (?:at )?\d{1,2}(?::\d\d)? [ap]\.m\.(?: [EC][SD]?T)?)?',
        }.items():
            results = [f'{i}={m[0]}' for i,p in enumerate(pages,1) for m in re.finditer(pattern,p,re.I)]
            row[key] = '|'.join(dict.fromkeys(results))
        for key, pattern in {'wti':r'\bWTI\b|West Texas Intermediate',
                             'outlook':r'uncertaint(y|ies)',
                             'revision':r'\b(correct(ed|ion|ions)|revis(ed|ion|ions)|reissued|errata)\b'}.items():
            row[key] = '|'.join(str(i) for i,p in enumerate(pages,1) if re.search(pattern,p,re.I))
        row['status']='dated'

def main():
    out = Path('S13_inventory.csv')
    stop = False
    with out.open('x',encoding='utf-8',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=COLS,lineterminator='\n')
        writer.writeheader()
        for y,q in SLOTS:
            c=f'{y%100}0{q}'
            url=f'https://www.dallasfed.org/-/media/Documents/research/surveys/des/{y}/{c}/des{c}.pdf'
            row=dict(slot=f'{y}Q{q}',url=url,status='not_checked')
            if not stop:
                try:
                    with requests.get(url,allow_redirects=False,timeout=22) as r:
                        row.update(status=str(r.status_code))
                        if r.status_code in (401,403,407,429,451):
                            stop=True
                        elif r.status_code==200:
                            if r.content.startswith(b'%PDF'):
                                parse(r.content,row,y,q)
                            else:
                                row.update(status='not_pdf')
                                stop=True
                except requests.exceptions.RequestException as exc:
                    row.update(status=type(exc).__name__)
                    stop=not isinstance(exc,requests.exceptions.Timeout)
                except Exception as exc:
                    row.update(status=type(exc).__name__)
                    stop=True
                print(row,flush=True)
                time.sleep(1)
            writer.writerow(row)
            fh.flush()

if __name__=="__main__":
    main()
