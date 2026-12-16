"""Fail closed before source CSV numeric parsing. No model or network code."""
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation
import csv,io
from .contract import GateError,MAX_BODY,SERIES,require,url

MISSING=('', '.', 'NA', 'NaN')

def validate(row,response,number=Decimal):
    require(row['series'] in SERIES,'unexpected series')
    try:d=date.fromisoformat(row['vintage']);origin=date.fromisoformat(row['origin'])
    except ValueError as e:raise GateError('invalid query clock') from e
    require(origin==d+timedelta(days=2),'origin/vintage clock')
    require(row['cosd']==str(d-timedelta(days=21)) and row['coed']==str(d),'request window')
    require(response['requested_url']==url(row),'unexpected request URL')
    require(response['final_url']==response['requested_url'],'final URL mismatch')
    require(response['status']==200 and not response.get('error'),'HTTP/transport failure')
    types=[v for k,v in response['headers'].items() if k.lower()=='content-type']
    require(len(types)==1 and types[0].split(';')[0].strip().lower()=='application/csv','content type')
    body=response['body']
    require(isinstance(body,bytes) and len(body)<=MAX_BODY,'body size/type')
    first,separator,rest=body.partition(b'\n')
    try:header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')]),[])
    except (UnicodeError,csv.Error) as e:raise GateError('unreadable header') from e
    expected=['observation_date',row['series']+'_'+row['vintage'].replace('-','')]
    require(header==expected,'exact vintage header mismatch')
    # Only after the verified header is the remainder treated as CSV.
    try:raw=list(csv.reader(io.StringIO(rest.decode('utf-8')))) if separator else []
    except (UnicodeError,csv.Error) as e:raise GateError('unreadable CSV') from e
    dated=[];seen=set();previous=None
    for cells in raw:
        require(len(cells)==2,'CSV row width')
        try:day=date.fromisoformat(cells[0])
        except ValueError as e:raise GateError('invalid observation date') from e
        require(row['cosd']<=str(day)<=row['coed'] and str(day)<=row['vintage'],'observation window/future')
        require(day not in seen and (previous is None or day>previous),'duplicate/unsorted date')
        seen.add(day);previous=day;dated.append((day,cells[1]))
    points=[]
    for day,raw_value in dated:
        if raw_value in MISSING:points.append((day,None));continue
        try:value=number(raw_value)
        except (InvalidOperation,ValueError) as e:raise GateError('invalid numeric source value') from e
        require(value.is_finite(),'non-finite source value')
        # Preserve the raw body for diagnosis; unusual index signs are never NA.
        require(value>0,'nonpositive volatility index requires source review')
        points.append((day,value))
    known=[(d,v) for d,v in points if v is not None]
    return dict(points=points,rows=len(points),known=len(known),na=len(points)-len(known),
        last_observation=str(points[-1][0]) if points else None,
        last_finite_observation=str(known[-1][0]) if known else None)
