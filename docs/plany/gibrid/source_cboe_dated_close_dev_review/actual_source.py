"""Independent CLOSE-only source grammar and fixed lag2 states; no filesystem."""
from dataclasses import dataclass
from datetime import date,datetime,time,timedelta
from decimal import Decimal,InvalidOperation
from hashlib import sha256
from bisect import bisect_right
from io import BytesIO
from zoneinfo import ZoneInfo
import re,json
START,END=date(2014,1,1),date(2018,12,31);MOSCOW=ZoneInfo('Europe/Moscow')
@dataclass(frozen=True)
class Row:
    day:date
    status:str
    value:object
    raw_sha:str
    canonical_sha:object

def canonical(value):
    if value is None:return None
    t=value.as_tuple();digits=''.join(str(d) for d in t.digits);clean=digits.rstrip('0')
    sign=t.sign;exp=t.exponent+len(digits)-len(clean)
    if not clean:sign,clean,exp=0,'0',0
    return sha256(json.dumps([sign,[int(d) for d in clean],exp],separators=(',',':')).encode()).hexdigest()

def token(raw):
    digest=sha256(raw).hexdigest();text=raw.strip(b' \t');value=None
    if text in (b'',b'.',b'NA',b'N/A'):status='SOURCE_MISSING'
    elif text.lower() in (b'nan',b'+nan',b'-nan',b'inf',b'+inf',b'-inf',b'infinity',b'+infinity',b'-infinity'):status='INVALID_NONFINITE'
    elif re.fullmatch(rb'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',text) is None:status='INVALID_TOKEN'
    else:
        try:value=Decimal(text.decode('ascii'))
        except (InvalidOperation,ValueError):status='INVALID_TOKEN'
        else:
            if not value.is_finite():status='INVALID_NONFINITE';value=None
            else:status='POSITIVE_FINITE' if value>0 else 'FINITE_NONPOSITIVE'
    return status,value,digest,canonical(value)

def parse(blob):
    stream=BytesIO(blob);first=stream.readline().rstrip(b'\r\n');assert first.removeprefix(b'\xef\xbb\xbf')==b'DATE,OPEN,HIGH,LOW,CLOSE'
    result=[];previous=None
    while True:
        line=stream.readline()
        if not line:break
        raw=line.rstrip(b'\r\n')
        if not raw:continue
        stamp,sep,_=raw.partition(b',');assert sep and re.fullmatch(rb'[0-9]{2}/[0-9]{2}/[0-9]{4}',stamp)
        observed=datetime.strptime(stamp.decode('ascii'),'%m/%d/%Y').date();assert previous is None or observed>previous
        if observed>END:break
        previous=observed
        if observed<START:continue
        assert raw.count(b',')==4
        close=raw.rpartition(b',')[2]  # Other OHLC bytes are never decoded.
        result.append(Row(observed,*token(close)))
    return tuple(result)

def pick(rows,origin):
    j=bisect_right(tuple(row.day for row in rows),origin-timedelta(days=2))-1
    return rows[j] if j>=0 else None

def view(rows,origin):
    row=pick(rows,origin)
    if row is None:return dict(status='NO_CANONICAL_ROW',observation_date=None,age_days=None,eligible=False)
    return dict(status=row.status,observation_date=str(row.day),age_days=(origin-row.day).days,eligible=row.status=='POSITIVE_FINITE')

def pair(a,b,origin):
    left,right=view(a,origin),view(b,origin)
    status='PAIR_SOURCE_UNUSABLE' if not(left['eligible'] and right['eligible']) else 'PAIR_NOT_ALIGNED' if left['observation_date']!=right['observation_date'] else 'PAIR_SAME_OBSERVATION'
    return dict(origin=str(origin),status=status,VIX=left,VIX3M=right)

def counterfactual(rows,origin):
    cut=origin-timedelta(days=2);chosen=pick(rows,origin)
    truncated=tuple(r for r in rows if r.day<=cut)
    changed=tuple(r if r.day<=cut else Row(r.day,'POSITIVE_FINITE',Decimal('777'),'FAKE','FAKE') for r in rows)
    assert pick(truncated,origin)==pick(changed,origin)==chosen
    if chosen is not None:
        known=datetime.combine(chosen.day+timedelta(days=1),time.max,MOSCOW)
        assert known<datetime.combine(origin,time.min,MOSCOW) and known<datetime.combine(origin,time(9),MOSCOW)
