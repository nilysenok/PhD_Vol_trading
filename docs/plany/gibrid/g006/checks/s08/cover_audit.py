"""Card S08-Mб 7991c4093. First-page PDF text matrix coordinates, no retained text."""
from followup import *
from fetch import request
from inspect_pdf import cover

HEAD=re.compile('shorttermenergy(?:(?:and(summer|winter)fuelsoutlooksteo)|outlook)')


def classify(spans,height,key):
    # Physical y measured downwards from top. Merge adjacent baseline jitter within 2pt.
    lines=[]
    for y,x,s in sorted(spans,key=lambda a:a[:2]):
        if not lines or y-lines[-1][0]>2 or (y<height/2)!=(lines[-1][0]<height/2):
            lines.append([y,[]])
        lines[-1][1].append((x,s))
    blocks=[]
    for y,line in lines:
        s=re.sub('[^a-z0-9]','',''.join(clean(t) for _,t in sorted(line,key=lambda a:a[0])))
        blocks.extend((y,c) for c in s)
    chars=''.join(c for _,c in blocks)
    top=''.join(c for y,c in blocks if y<height/2)
    stamp=calendar.month_name[int(key[-2:])].lower()+key[:4]
    t=list(HEAD.finditer(top))
    first=t[0] if t else None
    ordinary=[m for m in HEAD.finditer(chars) if not m[1] and (not first or m.start()>first.start())]
    yp=lambda m:round(blocks[m.start()][0]/height,6)
    return dict(heading=(first[1] or 'standard') if first and stamp in top else 'unconfirmed',
                title_y=yp(first) if first else '',month_top=stamp in top,
                later_standard='|'.join(str(yp(m)) for m in ordinary))


def matrix_cover(page,key):
    if page.rotation:
        raise ValueError('rotation')
    top=float(page.cropbox.top)
    height=float(page.cropbox.height)
    spans=[]
    def visit(text,cm,tm,font,size):
        if not text.strip():
            return
        x=tm[4]*cm[0]+tm[5]*cm[2]+cm[4]
        y=top-(tm[4]*cm[1]+tm[5]*cm[3]+cm[5])
        if 0<=y<=height:
            spans.append((y,x,text))
    page.extract_text(visitor_text=visit)
    return classify(spans,height,key)


def inspect_cover(data,key):
    pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
    flags=matrix_cover(pdf.pages[0],key)
    if flags['heading']=='unconfirmed':
        return flags,[]
    texts=[clean(p.extract_text()) for p in list(pdf.pages)]
    cs=pdf_time(pdf.metadata.get('/CreationDate'))
    ms=pdf_time(pdf.metadata.get('/ModDate'))
    hits=events(texts,key)
    wti=[x for x in hits if x['event']=='window_candidate' and x['dates'].endswith('/explicit')]
    covered={x['dates'][:10] for x in wti}
    return dict(flags,pages=len(texts),created=cs.isoformat() if cs else '',
                modified=ms.isoformat() if ms else '',
                reversed=str(cs>ms) if cs and ms and bool(cs.tzinfo)==bool(ms.tzinfo) else 'unknown',
                missing_pages='|'.join(str(i) for i,t in enumerate(texts,1) if not re.search('[a-z]{3}',t)),
                window_end=next(iter(covered)) if len(covered)==1 else '',
                window_pages='|'.join(str(x['page']) for x in wti)),hits


def main():
    guard()
    card=FOLDER/'ADD_COVER.md'
    assert subprocess.check_output(['git','show','7991c4093:'+str(card.relative_to(ROOT))],cwd=ROOT)==card.read_bytes()
    own={d['slot']:d for d in load(HERE/'slots.csv')}
    orig={d['slot']:d for d in load(FOLDER/'documents.csv')}
    assert list(own)==list(orig)==SLOTS
    assert all(own[k]['sha']==orig[k]['sha256'] and orig[k]['source']==BASE+names(k)[0] for k in SLOTS)
    with (HERE/'cover_matrix.csv').open('x') as out,(HERE/'cover_matrix_http.csv').open('x') as net, (HERE/'cover_matrix_events.csv').open('x') as ev:
        w=csv.DictWriter(out,fieldnames='slot sha heading title_y month_top later_standard pages created modified reversed missing_pages window_end window_pages'.split())
        wh=csv.DictWriter(net,fieldnames='slot url attempt utc status'.split())
        we=csv.DictWriter(ev,fieldnames='slot page kind seq local around event dates'.split())
        for writer in (w,wh,we):
            writer.writeheader()
        stopped=False
        for key in SLOTS:
            if stopped:
                w.writerow(dict(slot=key,heading='not_checked'))
                continue
            def only(name):
                assert name==names(key)[0]
                s,buf=request(name)
                return ('missing' if s in ('404','410') else s),buf
            meta,data,stopped=retrieve(key,wh.writerow,send=only)
            net.flush()
            if stopped or not data or meta['sha']!=own[key]['sha']:
                w.writerow(dict(slot=key,heading='no_version'))
                continue
            try:
                flags,hits=inspect_cover(data,key)
            except Exception as e:
                flags,hits=dict(heading='error_'+type(e).__name__),[]
            w.writerow(dict(slot=key,sha=meta['sha'],**flags))
            for hit in hits:
                we.writerow(dict(slot=key,**hit))
            out.flush()
            ev.flush()
            print(key,flags['heading'],flags.get('later_standard',''),flush=True)
            del data
            time.sleep(.25)


if __name__=='__main__':
    main()
