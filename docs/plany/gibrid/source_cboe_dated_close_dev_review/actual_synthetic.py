"""Independent actual reader's pure preparation; no actual quote bodies opened."""
from datetime import date
from decimal import Decimal,localcontext
from .actual_source import parse,token,canonical,pick,pair,counterfactual,Row
from pathlib import Path
from hashlib import sha256
import json

def check():
    blob=b'DATE,OPEN,HIGH,LOW,CLOSE\n12/31/2013,\xff,\xff,\xff,\xffPRE\n01/02/2014,\xff,\xff,\xff,1.2300\n01/03/2014,\xff,\xff,\xff,NA\n12/31/2018,\xff,\xff,\xff,0\n01/01/2019,\xffFUTURE\nBAD_DATE,\xffOPAQUE\n'
    rows=parse(blob);assert [r.status for r in rows]==['POSITIVE_FINITE','SOURCE_MISSING','FINITE_NONPOSITIVE']
    assert parse(blob.replace(b'\xffPRE',b'UNREAD').replace(b'\xffFUTURE\nBAD_DATE,\xffOPAQUE',b'\xffCHANGED'))==rows
    for value,status in [(b' N/A\t','SOURCE_MISSING'),(b'NaN','INVALID_NONFINITE'),(b'+Inf','INVALID_NONFINITE'),(b'-1','FINITE_NONPOSITIVE'),(b'1_000','INVALID_TOKEN'),(b'\xff','INVALID_TOKEN')]:assert token(value)[0]==status
    with localcontext() as c:c.prec=2;assert token(b'1.234567890123456789')[1]==Decimal('1.234567890123456789')
    assert canonical(Decimal('1.2300'))==canonical(Decimal('1.23')) and canonical(Decimal('-0'))==canonical(Decimal('0'))
    assert pick(rows,date(2014,1,4)).day==date(2014,1,2) and pick(rows,date(2014,1,5)).status=='SOURCE_MISSING'
    positive=(Row(date(2014,1,2),'POSITIVE_FINITE',Decimal('2'),'x','y'),)
    assert pair(rows,positive,date(2014,1,5))['status']=='PAIR_SOURCE_UNUSABLE'
    later=positive+(Row(date(2014,1,3),'POSITIVE_FINITE',Decimal('3'),'x','y'),)
    assert pair(later,positive,date(2014,1,5))['status']=='PAIR_NOT_ALIGNED'
    for origin in (date(2014,1,1),date(2014,1,4),date(2014,1,5),date(2018,12,31)):counterfactual(rows,origin)
    here=Path(__file__).resolve().parent;out=dict(passed=True,pure_only=True,actual_CLOSE_numeric_reads=0,other_OHLC_decoded=False,source_sha256={name:sha256((here/name).read_bytes()).hexdigest() for name in ('actual_check.py','actual_source.py','actual_synthetic.py')})
    (here/'actual_preparation.json').write_text(json.dumps(out,indent=2)+'\n')
    print('PASS independent actual CLOSE checker pure prep; actual quote reads0')

if __name__=='__main__':check()
