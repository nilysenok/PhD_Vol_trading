"""Secondary independent cover check with layout and PDF text spans."""
from title_review import *
from inspect_pdf import cover
import fitz


def labels(text):
    t=re.sub('[^a-z0-9]','',text[:420])
    words='october 2014 short term energy outlook and winter fuels steo'.split()
    return {f'pos_{w}':t.find(w) for w in words}


def main():
    guard()
    key='2014-10'
    independent={d['slot']:d for d in load(HERE/'slots.csv')}
    orig={d['slot']:d for d in load(FOLDER/'documents.csv')}
    assert orig[key]['sha256']==independent[key]['sha']
    def only(name):
        assert name=='oct14.pdf'
        s,buf=request(name)
        return ('missing' if s in ('404','410') else s),buf
    with (HERE/'layout_http.csv').open('x') as out:
        wr=csv.DictWriter(out,fieldnames='slot url attempt utc status'.split())
        wr.writeheader()
        meta,data,stop=retrieve(key,wr.writerow,send=only)
        if stop or not data or meta['sha']!=independent[key]['sha']:
            raise ValueError('recheck')
    pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
    span=fitz.open(stream=data,filetype='pdf')
    results=[]
    for method,first in [('pypdf',pdf.pages[0].extract_text()),
                         ('layout',pdf.pages[0].extract_text(extraction_mode='layout')),
                         ('spans',span[0].get_text()),('sorted',span[0].get_text(sort=True))]:
        text=clean(first)
        loc=labels(text)
        exact=explicit(text,key,False)
        results.append(dict(slot=key,method=method,check=cover(text,key),explicit=exact,**loc))
    with (HERE/'layout_header.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    if not any(r['explicit'] for r in results):
        print('insufficient heading evidence')
        return
    texts=[clean(p.extract_text()) for p in pdf.pages]
    created=pdf_time(pdf.metadata.get('/CreationDate'))
    modified=pdf_time(pdf.metadata.get('/ModDate'))
    rows=[dict(slot=key,**dict(meta,status='confirmed'),created=created.isoformat(),modified=modified.isoformat(),
                       reversed=str(created>modified),pages=len(pdf.pages),
                       missing_pages='|'.join(str(i) for i,t in enumerate(texts,1)
                                               if not re.search('[a-z]{3}',t)))]
    for file,items in [('layout_slots.csv',rows),('layout_events.csv',[dict(slot=key,**h) for h in events(texts,key)])]:
        with (HERE/file).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)


if __name__=='__main__':
    main()
