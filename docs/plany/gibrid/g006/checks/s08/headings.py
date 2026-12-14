"""Audit the main heading separately from the page footer. Cover page only."""
from title_review import *
from inspect_pdf import cover

def main_title(first,key):
    t=re.sub('[^a-z0-9]','',first[:480])
    stamp=calendar.month_name[int(key[-2:])].lower()+key[:4]
    loc=t.find(stamp)
    start=t.find('shortterm')
    match=re.search(r'shorttermenergy(and(summer|winter)fuels)?outlook(steo)?',t)
    label='unclear'
    if match and match.start()==start and 0<=start<165 and 0<=loc<165:
        label=match[2] or 'standard'
    return label,loc,start,t.find('steo')


def main():
    guard()
    own={d['slot']:d for d in load(HERE/'slots.csv')}
    orig={d['slot']:d for d in load(FOLDER/'documents.csv')}
    assert list(own)==list(orig)==SLOTS
    assert all(own[k]['sha']==orig[k]['sha256'] and orig[k]['source']==BASE+names(k)[0] for k in SLOTS)
    with (HERE/'headings.csv').open('x') as out,(HERE/'headings_http.csv').open('x') as net:
        w=csv.DictWriter(out,fieldnames='slot sha heading date_pos heading_pos steo_pos plain_heading match_all_page'.split())
        wh=csv.DictWriter(net,fieldnames='slot url attempt utc status'.split())
        w.writeheader()
        wh.writeheader()
        for key in SLOTS:
            def only(name):
                assert name==names(key)[0]
                s,buf=request(name)
                return ('missing' if s in ('404','410') else s),buf
            meta,data,stop=retrieve(key,wh.writerow,send=only)
            net.flush()
            if stop:
                print(key,'STOP')
                break
            if not data or meta['sha']!=own[key]['sha']:
                print(key,'unknown version')
                continue
            pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
            first=clean(pdf.pages[0].extract_text(extraction_mode='layout'))
            plain=clean(pdf.pages[0].extract_text())
            label,date_loc,title_loc,abbr=main_title(first,key)
            alternative=main_title(plain,key)[0]
            w.writerow(dict(slot=key,sha=meta['sha'],heading=label,date_pos=date_loc,
                            heading_pos=title_loc,steo_pos=abbr,plain_heading=alternative,
                            match_all_page=cover(plain,key)))
            out.flush()
            print(key,label,alternative,flush=True)
            del data,pdf
            time.sleep(.25)


if __name__=='__main__':
    main()
