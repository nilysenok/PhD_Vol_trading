"""DEV CLOSE-only parser. Other OHLC, pre2014 and post2018 prices stay opaque."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal,InvalidOperation
from hashlib import sha256
from io import BytesIO
import re
START,END=date(2014,1,1),date(2018,12,31)
MISSING=(b'',b'.',b'NA',b'N/A')
HEADER=b'DATE,OPEN,HIGH,LOW,CLOSE'


class Stop(RuntimeError):pass

def need(condition,message):
    if not condition:raise Stop(message)


@dataclass(frozen=True)
class CloseRow:
    date:date
    status:str
    value:object
    raw_close_sha256:str


def classify(token):
    digest=sha256(token).hexdigest();token=token.strip(b' \t')
    if token in MISSING:return 'SOURCE_MISSING',None,digest
    if token.lower() in (b'nan',b'+nan',b'-nan',b'inf',b'+inf',b'-inf',b'infinity',b'+infinity',b'-infinity'):
        return 'INVALID_NONFINITE',None,digest
    if re.fullmatch(rb'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token) is None:
        return 'INVALID_TOKEN',None,digest
    try:value=Decimal(token.decode('ascii'))
    except (InvalidOperation,ValueError):return 'INVALID_TOKEN',None,digest
    if not value.is_finite():return 'INVALID_NONFINITE',None,digest
    return ('POSITIVE_FINITE' if value>0 else 'FINITE_NONPOSITIVE'),value,digest


def read_close_rows(body):
    stream=BytesIO(body);header=stream.readline().rstrip(b'\r\n')
    if header.startswith(b'\xef\xbb\xbf'):header=header[3:]
    need(header==HEADER,'frozen OHLC header')
    rows=[];previous=None
    while True:
        line=stream.readline()
        if not line:break
        line=line.rstrip(b'\r\n')
        if not line:continue
        boundary=line.find(b',');need(boundary>=0,'date delimiter')
        token=line[:boundary];need(re.fullmatch(rb'\d{2}/\d{2}/\d{4}',token) is not None,'date field')
        m,d,y=(int(v) for v in token.split(b'/'));observed=date(y,m,d)
        need(previous is None or observed>previous,'date order/duplicates')
        if observed>END:break  # Before splitting/decoding ANY later price.
        previous=observed
        if observed<START:continue  # Pre2014 prices remain opaque too.
        need(line.count(b',')==4,'DEV row width')
        close=line[line.rfind(b',')+1:]
        status,value,digest=classify(close)
        rows.append(CloseRow(observed,status,value,digest))
    return tuple(rows)
