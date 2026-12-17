"""Column-local finite projection; raw grids remain forensic metadata only."""
from datetime import date,timedelta
from decimal import Decimal
from hashlib import sha256
import csv,io,json
from .schema import members,header_order

MISSING=('.', '')


def selected(body,row,metadata,vintage,numeric_authorized=False):
    assert numeric_authorized,'numeric source parsing requires explicit root authorization'
    assert vintage in row['vintages'].split()
    values=members(body);data=values[metadata['data_member']]
    assert sha256(data).hexdigest()==metadata['member_sha256'][metadata['data_member']]
    records=csv.reader(io.StringIO(data.decode('utf-8-sig')))
    order=header_order(next(records),row);assert order==metadata['vintage_order']
    position=order.index(vintage)+1;end=date.fromisoformat(vintage);start=end-timedelta(days=21)
    cells=[];previous=None
    # Validate selected-column dates/future cells before ANY Decimal conversion.
    for record in records:
        assert len(record)==len(order)+1
        d=date.fromisoformat(record[0]);assert previous is None or d>previous
        previous=d;assert row['obs_start']<=str(d)<=row['obs_end']
        token=record[position]
        if d>end:assert token in MISSING,'future selected column nonmissing BEFORE Decimal'
        elif d>=start and token not in MISSING:cells.append((d,token))
    finite=[]
    for d,token in cells:
        value=Decimal(token);assert value.is_finite(),'non-finite candidate'
        finite.append((d,value))  # negative and zero finite source values are valid
    return finite


def digest(finite):
    def canonical(value):
        sign,digits,exponent=value.as_tuple();digits=list(digits)
        while len(digits)>1 and digits[-1]==0:digits.pop();exponent+=1
        if not any(digits):sign,digits,exponent=0,[0],0
        return [sign,digits,exponent]
    content=[[str(d),canonical(v)] for d,v in finite]
    return sha256(json.dumps(content,separators=(',',':')).encode()).hexdigest()
