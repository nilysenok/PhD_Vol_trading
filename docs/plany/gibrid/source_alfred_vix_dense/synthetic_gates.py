"""Negative fixtures must fail before numeric source parsing where applicable."""
from decimal import Decimal
from .contract import GateError,MAX_BODY
from .gates import validate
from .fixtures import rows,response

def run():
    row=rows(1)[0];count=0
    def spy(value):
        nonlocal count
        count+=1
        return Decimal(value)
    cases=[]
    a=response(row);a['requested_url']+='&wrong=1';cases.append(a)
    a=response(row);a['final_url']='https://example.invalid/current';cases.append(a)
    for status in (301,429,502):
        a=response(row);a['status']=status;cases.append(a)
    a=response(row);a['headers']['Content-Type']='text/html';cases.append(a)
    a=response(row);a['body']=b'x'*(MAX_BODY+1);cases.append(a)
    a=response(row,'SECRET_NOT_A_NUMBER',header='VXVCLS_20261216');cases.append(a)
    a=response(row);a['body']=b'';cases.append(a)
    a=response(row);a['body']=a['body'].replace(b'2001-01-01,11',b'2001-01-02,SECRET_NOT_A_NUMBER');cases.append(a)
    a=response(row);a['body']+=b'2001-01-01,SECRET_NOT_A_NUMBER\n';cases.append(a)
    a=response(row);a['body']+=b'2000-12-31,SECRET_NOT_A_NUMBER\n';cases.append(a)
    a=response(row);a['body']+=b'bad-date,SECRET_NOT_A_NUMBER\n';cases.append(a)
    a=response(row);a['body']+=b'2001-01-01,1,2\n';cases.append(a)
    a=response(row);a['body']+=b'\xff';cases.append(a)
    for item in cases:
        count=0
        try:validate(row,item,number=spy)
        except GateError:pass
        else:raise AssertionError('header/date/protocol mutation admitted')
        assert count==0,'numeric parsing occurred before metadata/date gate'
    for field,value in [('origin','2001-01-02'),('cosd','2000-01-01'),('coed','2001-01-02'),('series','OTHER')]:
        changed={**row,field:value};count=0
        try:validate(changed,response(changed),number=spy)
        except GateError:pass
        else:raise AssertionError('request clock/series mutation admitted')
        assert count==0
    for raw in ('Infinity','-Infinity','bad','0','-1'):
        try:validate(row,response(row,raw))
        except GateError:pass
        else:raise AssertionError('invalid/nonpositive source value admitted')
    good=validate(row,response(row,'11'))
    assert good['rows']==1 and good['known']==1
    na=validate(row,response(row,'.'));assert na['na']==1 and na['known']==0
    empty=response(row);empty['body']=empty['body'].split(b'\n')[0]+b'\n'
    assert validate(row,empty)['rows']==0
    return dict(protocol_date_mutations=len(cases)+4,numeric_mutations=5,
                bad_header_numeric_calls=0,provider_na=True,provider_empty=True)
