"""One fixed URL with previously matched hash, inspect only document metadata."""
from followup import *
from inspect_pdf import dates
from fetch import request


def candidate(data):
    pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
    first=clean(pdf.pages[0].extract_text())
    tight=re.sub(r'[^a-z0-9]','',first[:480])
    # Support irregular kerning and long combined title in regular issues.
    result=dict(series=tight.find('shorttermenergyoutlook'),
                month=tight.find('october2014'),indicator=tight.find('october'),
                year=tight.find('2014'),proof='|'.join(d for a,b,d,m in dates(first[:160],'2014-10') if m=='explicit'))
    if min(result['series'],result['month'])<0:
        return result,{},[]
    if max(result['series'],result['month'])>=165:
        return result,{},[]
    rivals={f'{a[2]}-{MONTHS[a[1].rstrip(".")]:02}' for a in YM.finditer(first[:160])}
    if rivals-{'2014-10'}:
        return result,{},[]
    texts=[first]+[clean(p.extract_text()) for p in list(pdf.pages)[1:]]
    created=pdf_time(pdf.metadata.get('/CreationDate'))
    modified=pdf_time(pdf.metadata.get('/ModDate'))
    return result,dict(status='confirmed',created=created.isoformat(),modified=modified.isoformat(),
                       reversed=str(created>modified),pages=len(pdf.pages),
                       missing_pages='|'.join(str(i) for i,t in enumerate(texts,1)
                                               if not re.search('[a-z]{3}',t))),events(texts,'2014-10')


def main():
    guard()
    key='2014-10'
    independent={d['slot']:d for d in load(HERE/'slots.csv')}
    orig={d['slot']:d for d in load(FOLDER/'documents.csv')}
    assert orig[key]['sha256']==independent[key]['sha']
    assert orig[key]['source']==BASE+'oct14.pdf'
    assert all(x['status']=='confirmed' for x in load(HERE/'seasonal_slots.csv'))
    def only(name):
        assert name=='oct14.pdf'
        s,buf=request(name)
        return ('missing' if s in ('404','410') else s),buf
    with (HERE/'title_http.csv').open('x') as out:
        wr=csv.DictWriter(out,fieldnames='slot url attempt utc status'.split())
        wr.writeheader()
        meta,data,stop=retrieve(key,wr.writerow,send=only)
        if stop or not data or meta['sha']!=independent[key]['sha']:
            raise ValueError('recheck')
    where,fields,hits=candidate(data)
    print(where,fields)
    meta.update(fields)
    rows=[dict(slot=key,**meta,**where)]
    for file,items in [('title_slots.csv',rows),('title_events.csv',[dict(slot=key,**h) for h in hits])]:
        if not items:
            continue
        with (HERE/file).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)


if __name__=='__main__':
    main()
