"""S08-M, independent. One authenticated HTTPS connection per request."""
import calendar
import datetime as dt
import hashlib
import http.client
import re
import ssl
import time
from pathlib import Path
import certifi

HOST='www.eia.gov'
PREFIX='/outlooks/steo/archives/'
BASE='https://'+HOST+PREFIX
HERE=Path(__file__).resolve().parent
SOURCES=HERE.parents[1]/'sources'
SLOTS=[f'{y}-{m:02}' for y in range(2014,2020) for m in range(1,13)]
KNOWN=dict(re.findall(r'^([a-z]+\d{2}\.pdf)\s+([0-9a-f]{64})$',
                      (SOURCES/'REVIEW540.md').read_text(),flags=re.M))
assert len(KNOWN)==7

def names(key):
    if key not in SLOTS:
        raise ValueError('outside permit')
    stem=calendar.month_abbr[int(key[-2:])].lower()
    variants=[stem,stem.title()]+(['sept','Sept'] if stem=='sep' else [])
    return [s+key[2:4]+'.pdf' for s in variants]


def request(name):
    if name not in {f for k in SLOTS for f in names(k)}:
        raise ValueError('URL')
    ctx=ssl.create_default_context(cafile=certifi.where())
    conn=http.client.HTTPSConnection(HOST,timeout=35,context=ctx)
    try:
        conn.request('GET',PREFIX+name,headers={'Accept':'application/pdf','Connection':'close'})
        r=conn.getresponse()
        if r.status!=200:
            return str(r.status),None
        sig=r.read(5)
        if sig!=b'%PDF-':
            return 'non_pdf',None
        return '200',sig+r.read()
    except ssl.SSLCertVerificationError:
        return 'certificate',None
    except ssl.SSLError:
        return 'tls_error',None
    except (OSError,http.client.HTTPException):
        return 'network',None
    finally:
        conn.close()


def retrieve(key,log,send=request,wait=time.sleep):
    for name in names(key):
        for attempt in (1,2):
            stamp=dt.datetime.now(dt.timezone.utc).isoformat()
            status,doc=send(name)
            log(dict(slot=key,url=BASE+name,attempt=attempt,utc=stamp,status=status))
            if status in ('401','403','429','certificate','tls_error'):
                return {'status':'denied','name':name},None,True
            if status in ('404','410'):
                break
            if status=='200':
                digest=hashlib.sha256(doc).hexdigest()
                known=KNOWN.get(names(key)[0])
                return dict(status='received',name=name,sha=digest,size=len(doc),
                            sample='same' if digest==known else 'different' if known else ''),doc,False
            transient=status=='network' or re.fullmatch('5[0-9]{2}',status)
            if transient and attempt==1:
                wait(2)
                continue
            return dict(status='unreadable' if status=='non_pdf' else 'technical',name=name),None,False
    return dict(status='missing',name=name),None,False
