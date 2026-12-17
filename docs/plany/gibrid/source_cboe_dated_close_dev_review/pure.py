"""Independent invented CLOSE tokens/clock/pair/prefix checks; no actual quote reads."""
from datetime import date,datetime,timedelta,timezone
from decimal import Decimal,localcontext
from ..source_cboe_dated_close_dev import reader as R,states as S
from ..source_cboe_dated_close_dev.runner import value_sha

def check():
    raw=R.HEADER+b'\n12/31/2013,\xffP,\xffP,\xffP,\xffPRE\n01/02/2014,\xffO,BAD,NaN, +1.23400E+1 \n01/03/2014,\xffO,\xffH,\xffL,N/A\n12/31/2018,\xffO,\xffH,\xffL,-0\n01/01/2019,\xffFUTURE\nBAD_DATE,\xffOPAQUE\n'
    rows=R.read_close_rows(raw);assert len(rows)==3 and rows[0].value==Decimal('12.34')
    assert [r.status for r in rows]==['POSITIVE_FINITE','SOURCE_MISSING','FINITE_NONPOSITIVE']
    mutated=raw.replace(b'\xffPRE',b'WHOLE_PRE_OPAQUE').replace(b'BAD,NaN',b'OTHER_OHLC,OTHER_OHLC').replace(b'\xffFUTURE\nBAD_DATE,\xffOPAQUE',b'CHANGED\n\xffWHATEVER')
    assert R.read_close_rows(mutated)==rows
    for token,status in [(b'  NA\t','SOURCE_MISSING'),(b'.','SOURCE_MISSING'),(b'-1.0','FINITE_NONPOSITIVE'),(b'0','FINITE_NONPOSITIVE'),(b'NaN','INVALID_NONFINITE'),(b'-Infinity','INVALID_NONFINITE'),(b'1_000','INVALID_TOKEN'),(b'\xff','INVALID_TOKEN')]:assert R.classify(token)[0]==status
    with localcontext() as context:
        context.prec=2
        assert R.classify(b'1.234567890123456789')[1]==Decimal('1.234567890123456789')
    assert value_sha(Decimal('1.2300'))==value_sha(Decimal('1.23')) and value_sha(Decimal('-0'))==value_sha(Decimal('0'))
    origin=date(2014,1,5);assert S.state(rows,origin)['status']=='SOURCE_MISSING'
    other=(R.CloseRow(date(2014,1,2),'POSITIVE_FINITE',Decimal('2'),'x'),)
    assert S.pair(rows,other,origin)['status']=='PAIR_SOURCE_UNUSABLE'
    latest=(other[0],R.CloseRow(date(2014,1,3),'POSITIVE_FINITE',Decimal('3'),'y'))
    assert S.pair(latest,other,origin)['status']=='PAIR_NOT_ALIGNED'  # No older common-date search.
    for d in (date(2014,1,1),date(2014,1,4),origin,date(2018,12,31)):assert S.verify_prefix(rows,d)
    assert S.selected(rows,date(2014,1,4)).date==date(2014,1,2) and S.selected(rows,origin).date==date(2014,1,3)
    for t in (date(2014,10,24),date(2014,10,25),date(2016,2,28)):
        known=S.contract_available_from(t);s=t+timedelta(days=2)
        assert known<datetime.combine(s,datetime.min.time(),S.MOSCOW) and known<datetime.combine(s,datetime.min.time(),S.MOSCOW)+timedelta(hours=9)
        assert known.astimezone(timezone.utc).utcoffset()==timedelta(0)
    return dict(passed=True,exactDecimal=True,other_OHLC_and_outside_prefix_opaque=True,no_older_positive_fill=True,no_older_common_date_search=True,strict_lag2_clock=True,source_value_reads=0,actual_price_reads=0)
