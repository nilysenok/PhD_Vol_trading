"""Independent date-contract as-of check, invented rows only; no actual mode."""
from datetime import date
from .receipt834_diagnostic import state


def reference(rows,origin,conservative):
    day=date.fromisoformat(origin);eligible=[]
    for row in rows:
        if not row['available_from'] or row['receipt'] in ('','NaT'):continue
        receipt=date.fromisoformat(row['receipt']);available=date.fromisoformat(row['available_from'])
        if receipt>=day:continue
        if available>day or (conservative and available==day):continue
        eligible.append(row)
    empty=dict(status='NO_AVAILABLE_STATE',alarm=0,attempt='',m='',log_e='',receipt='',available_from='',last_valid_m='',last_valid_log_e='')
    if not eligible:return empty
    latest=sorted(eligible,key=lambda row:int(row['attempt']))[-1]
    valid=[r for r in eligible if r['status']=='VALID' and r['checked']=='1']
    previous=sorted(valid,key=lambda row:int(row['attempt']))[-1] if valid else {}
    result={k:latest[k] for k in ('status','attempt','m','log_e','receipt','available_from')}
    result.update(alarm=int(latest['alarm']) if latest['status']=='VALID' else 0,last_valid_m=previous.get('m',''),last_valid_log_e=previous.get('log_e',''))
    return result


def main():
    a=dict(attempt='1',receipt='2018-01-02',available_from='2018-01-03',status='VALID',checked='1',m='1.2',log_e='10',alarm='1')
    b=dict(a,attempt='2',receipt='2018-01-04',available_from='2018-01-05',m='.9',log_e='.1',alarm='0')
    terminal=dict(a,attempt='3',receipt='2018-01-06',available_from='2018-01-07',status='KILLED_RAW',checked='0',m='',log_e='-inf')
    future=dict(a,attempt='4',receipt='2018-01-08',available_from='2018-01-08')
    pending=dict(a,attempt='5',receipt='NaT',available_from='',status='PENDING',checked='0',m='',log_e='')
    for rows in ([a,b,terminal,future,pending],[],[a]):
        for origin in ('2018-01-02','2018-01-03','2018-01-05','2018-01-07','2018-01-08'):
            for conservative in (False,True):assert state(rows,origin,conservative)==reference(rows,origin,conservative)
    assert state([a,b],'2018-01-05')['alarm']==0  # No sticky alarm or maximum capital.
    assert state([a,b,terminal],'2018-01-07')['status']=='KILLED_RAW'
    assert state([a,b,terminal],'2018-01-07')['last_valid_m']=='.9'
    censored=dict(terminal,status='CENSORED_AUDIT',log_e='')
    assert state([a,b,censored],'2018-01-07')['status']=='CENSORED_AUDIT'
    assert state([a,b,censored],'2018-01-07')['alarm']==0
    separate={start:state(rows,'2018-01-05') for start,rows in ((2015,[a]),(2016,[b]))}
    assert separate[2015]['alarm']==1 and separate[2016]['alarm']==0
    print('PASS independent date-asof/receipt-strict/09boundary/bothviews/terminal/stale/nonsticky/separate-start; actual0')


if __name__=='__main__':main()
