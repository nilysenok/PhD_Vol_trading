"""In-memory pypdf extraction, retaining event labels and calendar fields only."""
import calendar
import datetime as dt
import io
import logging
import re
import unicodedata
import warnings
import pypdf
logging.disable(logging.CRITICAL)

MONTHS={v.lower():i for seq in (calendar.month_name,calendar.month_abbr)
        for i,v in enumerate(seq) if i}
MONTHS['sept']=9
MON=r'(?:'+r'|'.join(sorted(MONTHS,key=len,reverse=True))+r')\.?'
TITLE=r'\bshort[\s-]*term\s*energy\s*outlook\b'
YM=re.compile(r'\b('+MON+r')\s+((?:19|20)\d\d)\b')
DAY=re.compile(r'\b('+MON+r')\s+(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\b(?:,?\s+((?:19|20)\d\d)\b)?')
NUM=re.compile(r'\b(\d{1,2})/(\d{1,2})/((?:19|20)\d\d)\b')
TERM=re.compile(r'\b(releas|publish|issu|post|updat|revis|correct|amend|errat|original|supersed|replac|chang)\w*')
FIVE=re.compile(r'\b(?:5|five)[-\s]+(?:consecutive\s+)?(?:trading|business|market)[-\s]+days?\b')
W=re.compile(r'\bwti\b|west texas intermediate')
OPTIONS=re.compile(r'\boptions?\b|implied volatility')
GAS=re.compile(r'natural gas|henry hub')
PAST=re.compile(r'(last|previous|prior) year|year (ago|earlier)|same (time|period) (?:in|of)|a year (?:ago|earlier)')
TAGS=dict(title=TITLE,steo=r'\bsteo\b',agency=r'\beia\b|energy information administration',
          planned=r'\bwill\b|scheduled|upcoming|next release|expected to|plans to',
          prepare=r'complet|prepar|cut[- ]?off|model (?:was )?run|finalized|simulations?',
          foreign=r'\b(?:noaa|opec|bea|usda|bls|federal reserve|eurostat|census|iea|baker hughes|ihs)\b',
          other=r'weekly petroleum|monthly energy review|petroleum supply|monthly crude|monthly production|annual energy outlook|winter fuels|monthly report',
          fragment=r'\b(?:statement|sentence|paragraph|page|text|section|figure|table|chart|footnote|word|graph|caption|passage|label|phrase|headline|bullet|link)s?\b',
          revision=r'correct|errat|revis|amend|updat|replac|supersed',
          original=r'original|initially|first (?:posted|published|released)',
          public=r'publish|releas|post(?:ed|ing)|issued',
          issue=r'\bissue\b|\bedition\b',prior=r'(previous|last|earlier) (?:month|year)|month ago',
          series=r'\b(?:data|statistics|estimates?|report|index|survey|outlook)\b',
          market=r'\bwt[il]\b|options?|futures|trading days|market prices|implied volatility',
          macro=r'price|increase|decrease|demand|barrel|supply|output|production|growth|consumption|electricity|inventor',
          mistake=r'error|mistake|incorrect|misstat|typograph|should (?:be|have)|inadvertently')


def clean(s):
    s=unicodedata.normalize('NFKC',s or '').lower().replace('\xad','')
    s=re.sub('[‐‑‒–—−]','-',s)
    s=re.sub(r'(?<=[a-z])-\s*\n\s*(?=[a-z])','',s)
    s=re.sub(r'\s+',' ',s).strip()
    return s


def pdf_time(s):
    if not s:
        return None
    m=re.fullmatch(r"(?:D:)?(\d{14})(Z|[+-]\d\d'?\d\d'?)?",str(s).strip())
    if not m:
        return None
    try:
        v=dt.datetime.strptime(m[1],'%Y%m%d%H%M%S')
        if m[2]:
            offset=m[2].replace("'",'')
            zone=(dt.timezone.utc if offset=='Z' else dt.timezone(
                (1 if offset[0]=='+' else -1)*dt.timedelta(hours=int(offset[1:3]),minutes=int(offset[3:]))))
            v=v.replace(tzinfo=zone)
        return v
    except ValueError:
        return None


def cover(first,key):
    first=re.sub(r'([a-z])\s+(?=[a-z]\b)',r'\1',first) if not re.search(TITLE,first) else first
    title=re.search(TITLE,first)
    if not title:
        return 'no_title'
    dates={f'{m[2]}-{MONTHS[m[1].rstrip(".")]:02}' for m in YM.finditer(first)
           if title.start()-60<=m.start()<=title.end()+50}
    if not dates:
        return 'no_month'
    if len(dates)>1:
        return 'conflict'
    return 'confirmed' if key in dates else 'wrong_month'


def dates(text,key):
    for regex in (DAY,NUM):
        for m in regex.finditer(text):
            mo=MONTHS[m[1].rstrip('.')] if regex is DAY else int(m[1])
            if not m[3] and mo!=int(key[-2:]):
                continue
            try:
                d=dt.date(int(m[3] or key[:4]),mo,int(m[2]))
            except ValueError:
                continue
            yield m.start(),m.end(),str(d),('explicit' if m[3] else 'cover')


def tags(text):
    return '|'.join(k for k,v in TAGS.items() if re.search(v,text))


def classify(context):
    if re.search(TAGS['planned'],context):
        return 'plan_candidate'
    if re.search(TAGS['prepare'],context):
        return 'preparation_candidate'
    if re.search(TAGS['mistake'],context) or re.search(r'originally (?:published|posted|issued|released)|errat|correct(?:ed|ion)',context):
        return 'edition_candidate'
    if re.search(TAGS['foreign']+'|'+TAGS['other'],context):
        return 'other_candidate'
    return 'review'


def events(pages,key):
    # Number each hit by physical page. Include text spanning page breaks.
    hits=[]
    whole=' '.join(pages)
    ds=list(dates(whole,key))
    start=0
    for page,text in enumerate(pages,1):
        for j,m in enumerate(TERM.finditer(text),1):
            pos=start+m.start()
            near=whole[max(0,pos-135):pos+135]
            adjacent=whole[max(0,pos-330):pos+330]
            links=[(d,e,'before' if a<pos else 'after') for a,b,d,e in ds if pos-230<a<pos+230]
            hits.append(dict(page=page,kind=m[1],seq=j,local=tags(near),around=tags(adjacent),
                             event=classify(near),dates='|'.join('/'.join(x) for x in links)))
        for j,m in enumerate(re.finditer(TITLE+r'|\bsteo\b',text),1):
            pos=start+m.start()
            links=[(d,e,'before' if a<pos else 'after') for a,b,d,e in ds if pos-105<a<pos+105]
            if links:
                near=whole[max(0,pos-135):pos+135]
                hits.append(dict(page=page,kind='title_date',seq=j,local=tags(near),
                                 around=tags(whole[max(0,pos-330):pos+330]),event=classify(near),
                                 dates='|'.join('/'.join(x) for x in links)))
        for j,m in enumerate(FIVE.finditer(text),1):
            pos=start+m.start()
            nearby=whole[max(0,pos-600):pos+320]
            local=whole[max(0,pos-220):pos+100]
            links=[(a,d,e) for a,b,d,e in ds if pos<a<pos+100]
            for a,d,e in links:
                reason=[]
                before=whole[pos:a]
                if not re.search(r'\bend(?:ed|ing)?\b|\bthrough\b|\bto\b',before):
                    reason.append('unclear_end')
                if not W.search(nearby):
                    reason.append('no_wti')
                if not OPTIONS.search(nearby):
                    reason.append('no_option')
                if GAS.search(local):
                    reason.append('gas')
                if PAST.search(local) or int(d[:4])!=int(key[:4]):
                    reason.append('past')
                hits.append(dict(page=page,kind='five_days',seq=j,
                                 local='|'.join(label for label,pat in [('wti',W),('options',OPTIONS),('gas',GAS),('past',PAST)] if pat.search(local)),
                                 around=tags(nearby),event='|'.join(reason) or 'window_candidate',
                                 dates=d+'/'+e))
            if not links:
                hits.append(dict(page=page,kind='five_days',seq=j,local=tags(local),around=tags(nearby),
                                 event='no_near_date',dates=''))
        start+=len(text)+1
    return hits


def inspect_bytes(data,key):
    logging.getLogger('pypdf').disabled=True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            pdf=pypdf.PdfReader(io.BytesIO(data),strict=False)
            first=clean(pdf.pages[0].extract_text())
            check=cover(first,key)
            method='pypdf'
            if check in ('no_title','no_month'):
                # Only first page, still in memory. Do not retry a conflicting date.
                alt=clean(pdf.pages[0].extract_text(extraction_mode='layout'))
                alt_check=cover(alt,key)
                if alt_check not in ('no_title','no_month'):
                    first,check,method=alt,alt_check,'layout'
            result={'status':check,'pages':len(pdf.pages),'method':method}
            if check!='confirmed':
                return result,[]
            c=pdf_time((pdf.metadata or {}).get('/CreationDate'))
            m=pdf_time((pdf.metadata or {}).get('/ModDate'))
            result['created']=c.isoformat() if c else ''
            result['modified']=m.isoformat() if m else ''
            result['reversed']=str(c>m) if c and m and bool(c.tzinfo)==bool(m.tzinfo) else 'unknown'
            pages=[first]
            for page in list(pdf.pages)[1:]:
                try:
                    pages.append(clean(page.extract_text()))
                except Exception:
                    pages.append('')
            result['missing_pages']='|'.join(str(i) for i,t in enumerate(pages,1) if not re.search('[a-z]{3}',t))
            return result,events(pages,key)
        except Exception as e:
            return dict(status='unreadable',error=type(e).__name__),[]
