"""Full-window exact Decimal/NA comparison. Pure byte API, no filesystem/HTTP."""
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import csv,io
from .metadata import inspect,need,ParityStop


def raw_rows(data,delimiter,width,start,end):
    try:records=list(csv.reader(io.StringIO(data.decode('utf-8')),delimiter=delimiter))
    except (UnicodeError,csv.Error) as e:raise ParityStop('data encoding/schema') from e
    out={};previous=None
    for row in records:
        need(len(row)==width,'data row width')
        try:d=date.fromisoformat(row[0])
        except ValueError as e:raise ParityStop('bad date') from e
        need(start<=str(d)<=end,'date outside full requested window')
        need(d not in out and (previous is None or d>previous),'duplicate/unsorted observation')
        previous=d;out[d]=tuple(row[1:])
    return out

def solo_raw(binding,body,schema):
    need(sha256(body).hexdigest()==binding['body_sha256'],'reference SHA mismatch')
    first,separator,rest=body.partition(b'\n')
    try:header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')]),[])
    except (UnicodeError,csv.Error) as e:raise ParityStop('reference header') from e
    need(header==['observation_date',schema.series+'_'+binding['vintage'].replace('-','')],'reference exact header')
    need(binding['series']==schema.series and binding['vintage'] in schema.vintages,'reference identity')
    need(binding['observation_end']==binding['vintage'],'reference end/vintage')
    need(binding['observation_start']==str(date.fromisoformat(binding['vintage'])-timedelta(days=21)),'complete old21-day window required')
    return raw_rows(rest if separator else b'',',',2,binding['observation_start'],binding['observation_end'])

def compare(blob,schema,bindings,reference_bodies,number=Decimal):
    metadata=inspect(blob,schema)
    need(len(bindings)==len(schema.vintages) and {b['vintage'] for b in bindings}==set(schema.vintages),'complete exact references')
    # Headers, SHA and date geometry for ALL inputs are proven before Decimal.
    raw=raw_rows(metadata['data_remainder'],schema.delimiter,1+len(schema.vintages),schema.window_start,schema.window_end)
    columns=metadata['vintage_order']
    for d,values in raw.items():
        for vintage,value in zip(columns,values):
            if str(d)>vintage and value not in schema.missing:
                raise ParityStop('future cell not provider missing: STOP before Decimal',
                    dict(stage='FUTURE_PROVIDER_MISSING_GATE',observation_date=str(d),vintage=vintage))
    references={}
    for b in bindings:
        need(b['body'] in reference_bodies,'missing complete reference body')
        references[b['vintage']]=solo_raw(b,reference_bodies[b['body']],schema)
    windows={b['vintage']:(b['observation_start'],b['observation_end']) for b in bindings}
    projected={}
    for vintage,reference in references.items():
        start,end=windows[vintage]
        need(schema.window_start<=start<=end<=schema.window_end,'reference window beyond bulk request')
        grid={d:values[columns.index(vintage)] for d,values in raw.items() if start<=str(d)<=end}
        if set(grid)!=set(reference):
            extra=sorted(set(grid)-set(reference));missing=sorted(set(reference)-set(grid))
            raise ParityStop('full old-window date grid mismatch; absent-row is not NA',
                dict(stage='FULL_OLD_WINDOW_GRID',vintage=vintage,window=[start,end],
                    missing_from_bulk=[str(d) for d in missing],extra_in_bulk=[str(d) for d in extra],
                    extra_row_kinds={str(d):('PROVIDER_MISSING' if grid[d] in schema.missing else 'PRESENT_NONMISSING') for d in extra}))
        projected[vintage]=grid
    def value(text):
        if text in schema.missing:return None
        try:x=number(text)
        except (InvalidOperation,ValueError) as e:raise ParityStop('invalid decimal') from e
        need(x.is_finite(),'non-finite decimal');return x
    summaries=[]
    for vintage,reference in references.items():
        count=na=0
        for d in sorted(reference):
            actual=value(projected[vintage][d]);expected=value(reference[d][0])
            need(actual==expected,'exact Decimal/NA mismatch; no tolerance/fill')
            count+=1;na+=actual is None
        summaries.append(dict(vintage=vintage,full_window=list(windows[vintage]),rows=count,na=na,known=count-na))
    return dict(passed=True,zip_sha256=metadata['zip_sha256'],reference_windows=summaries,
        all_future_cells_missing=True,full_reference_grids_equal=True,
        outside_reference_numeric_cells_parsed=False,source_model_admission=False,predictor_admission=False)
