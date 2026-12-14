"""Re-read only exact known static addresses, store metadata separately."""
import calendar
import csv
import io
import re
import subprocess
import sys
import time
import pypdf
from fetch import HERE,SOURCES,BASE,retrieve,SLOTS,names
from check import ROOT,guard
from inspect_pdf import TITLE,events,pdf_time,clean,MONTHS,YM

SEASONS={'2015-04':'summer','2015-10':'winter'}
FOLDER=SOURCES/'s08'


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def explicit(first,key,seasonal):
    y,m=key.split('-')
    month=calendar.month_name[int(m)].lower()
    heading=(r'shorttermenergyand'+SEASONS[key]+r'fuelsoutlook\(steo\)'
             if seasonal else r'shorttermenergyoutlook')
    compact=re.sub(r'[-\s]','',first[:640])
    head=re.search(heading,compact)
    stamp=re.search(month+y,compact)
    if not head or not stamp or head.start()>220 or stamp.start()>220:
        return False
    competing={f'{a[2]}-{MONTHS[a[1].rstrip(".")]:02}' for a in YM.finditer(first[:max(100,head.end()+12)])}
    return not competing-{key}


def inspect(doc,key,seasonal):
    pdf=pypdf.PdfReader(io.BytesIO(doc),strict=False)
    first=clean(pdf.pages[0].extract_text())
    if not explicit(first,key,seasonal):
        first=clean(pdf.pages[0].extract_text(extraction_mode='layout'))
    if not explicit(first,key,seasonal):
        return dict(status='uncertain_title'),[]
    pages=[first]
    for page in list(pdf.pages)[1:]:
        try:
            pages.append(clean(page.extract_text()))
        except Exception:
            pages.append('')
    created=pdf_time(pdf.metadata.get('/CreationDate'))
    modified=pdf_time(pdf.metadata.get('/ModDate'))
    return dict(status='confirmed',created=created.isoformat() if created else '',
                modified=modified.isoformat() if modified else '',
                reversed=str(created>modified) if created and modified and bool(created.tzinfo)==bool(modified.tzinfo) else 'unknown',
                pages=len(pages),missing_pages='|'.join(str(i) for i,t in enumerate(pages,1)
                                                      if not re.search('[a-z]{3}',t))),events(pages,key)


def main():
    guard()
    assert sys.argv[1:] in (['--seasonal'],['--title-check'])
    seasonal=sys.argv[1]=='--seasonal'
    if seasonal:
        for path in (FOLDER/'ADD_SEASONAL.md',FOLDER/'documents.csv'):
            assert subprocess.check_output(['git','show','0a0225b92:'+str(path.relative_to(ROOT))],cwd=ROOT)==path.read_bytes()
    orig={d['slot']:d for d in load(FOLDER/'documents.csv')}
    independent={d['slot']:d for d in load(HERE/'slots.csv')}
    assert list(independent)==list(orig)==SLOTS
    assert all(r['status'] not in ('denied','not_checked') for r in independent.values())
    plan=list(SEASONS) if seasonal else [k for k,d in independent.items()
                                        if k not in SEASONS and d['status'] in ('no_title','no_month')]
    prefix='seasonal_' if seasonal else 'cover_'
    with (HERE/(prefix+'slots.csv')).open('x') as out,(HERE/(prefix+'events.csv')).open('x') as ev,(HERE/(prefix+'http.csv')).open('x') as http:
        slots=csv.DictWriter(out,fieldnames='slot status name sha size sample created modified reversed pages missing_pages'.split())
        hits=csv.DictWriter(ev,fieldnames='slot page kind seq local around event dates'.split())
        requests=csv.DictWriter(http,fieldnames='slot url attempt utc status'.split())
        for writer in (slots,hits,requests):
            writer.writeheader()
        stopped=False
        for key in plan:
            if stopped:
                slots.writerow(dict(slot=key,status='not_checked'))
                continue
            assert orig[key]['source']==BASE+names(key)[0] and independent[key]['name']==names(key)[0]
            from fetch import request
            def exact(name):
                if name!=names(key)[0]:
                    raise RuntimeError('No variant names in recheck')
                status,buf=request(name)
                return ('not_found' if status in ('404','410') else status),buf
            doc,buf,stopped=retrieve(key,requests.writerow,send=exact)
            if buf:
                if doc['sha']!=orig[key]['sha256'] or doc['sha']!=independent[key]['sha']:
                    doc['status']='sha_mismatch'
                else:
                    info,metadata=inspect(buf,key,seasonal)
                    doc.update(info)
                    for hit in metadata:
                        hits.writerow(dict(slot=key,**hit))
                del buf
            slots.writerow(dict(slot=key,**doc))
            print(key,doc['status'],flush=True)
            if not stopped:
                time.sleep(.25)


if __name__=='__main__':
    main()
