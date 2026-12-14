"""Recheck unidentified title coordinates only. No content beyond the cover."""
from cover_audit import *
from compare import index


def main():
    guard()
    slots=index(load(HERE/'cover_matrix.csv'))
    assert list(slots)==SLOTS and all(d['sha'] for d in slots.values())
    with (HERE/'cover_question_http.csv').open('x') as out,(HERE/'cover_question.csv').open('x') as result:
        wh=csv.DictWriter(out,fieldnames='slot url attempt utc status'.split())
        wh.writeheader()
        fields=['slot','method','standard','summer','winter','steo','month','near_stem','term','energy','and','fuels','outlook']
        w=csv.DictWriter(result,fieldnames=fields)
        w.writeheader()
        for key,row in slots.items():
            if row['heading']!='unconfirmed':
                continue
            def only(name):
                assert name==names(key)[0]
                s,buf=request(name)
                return ('not_found' if s in ('404','410') else s),buf
            meta,data,stop=retrieve(key,wh.writerow,send=only)
            if stop or not data or meta['sha']!=row['sha']:
                raise ValueError('recheck')
            pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
            first=pdf.pages[0]
            spans=[]
            def vis(t,cm,tm,font,size):
                y=1-(tm[4]*cm[1]+tm[5]*cm[3]+cm[5]-float(first.cropbox.bottom))/float(first.cropbox.height)
                if 0<=y<.5:
                    spans.append((y,tm[4]*cm[0]+tm[5]*cm[2]+cm[4],t))
            first.extract_text(visitor_text=vis)
            for method,s in [('matrix',''.join(t for _,_,t in sorted(spans))),
                             ('layout',first.extract_text(extraction_mode='layout'))]:
                t=re.sub('[^a-z0-9]','',clean(s)[:340])
                stamp=calendar.month_name[int(key[-2:])].lower()+key[:4]
                flags=dict(slot=key,method=method,standard=t.find('shorttermenergyoutlook'),
                           summer=t.find('shorttermenergyandsummerfuelsoutlook'),
                           winter=t.find('shorttermenergyandwinterfuelsoutlook'),
                           steo=t.find('steo'),month=t.find(stamp),near_stem=t.find('short'))
                for word in ('term','energy','and','fuels','outlook'):
                    flags[word]=t.find(word)
                w.writerow(flags)
                print(flags)


if __name__=='__main__':
    main()
