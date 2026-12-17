"""Artificial CLOSE-only parsing, status, pairing, clock and future invariance."""
from pathlib import Path
from datetime import date,datetime,time,timedelta
from decimal import Decimal
from unittest.mock import patch
import json,socket
from . import admission as A
from .reader import read_close_rows,classify,CloseRow,Stop
from .states import state,pair,selected,verify_prefix,contract_available_from,MOSCOW
from .runner import run,value_sha
HERE=Path(__file__).resolve().parent


def denied(call):
    try:call()
    except (Stop,ValueError,UnicodeError):return
    raise AssertionError('unsafe fixture admitted')


def row(d,value,status='POSITIVE_FINITE'):
    return CloseRow(date.fromisoformat(d),status,Decimal(value) if value is not None else None,'SYNTHETIC')


def main():
    def no_socket(*a,**k):raise AssertionError('no network in source-value preparation')
    with patch.object(socket.socket,'connect',no_socket):
        data=b'DATE,OPEN,HIGH,LOW,CLOSE\n12/31/2013,\xff,\xff,\xff,\xff\n'
        data+=b'01/02/2014,\xffOPEN,NaN,BAD,12.3400\n01/03/2014,\xff,\xff,\xff,NA\n'
        data+=b'01/02/2018,\xff,\xff,\xff,0\n12/31/2018,\xff,\xff,\xff,-2\n'
        data+=b'01/01/2019,\xffCLOSED_FUTURE_PRICE\nNOT_A_DATE,\xffLATER_OPAQUE\n'
        parsed=read_close_rows(data)
        assert len(parsed)==4 and parsed[0].value==Decimal('12.34')
        assert [x.status for x in parsed]==['POSITIVE_FINITE','SOURCE_MISSING','FINITE_NONPOSITIVE','FINITE_NONPOSITIVE']
        for token in (b'',b'.',b'NA',b'N/A',b' NA\t'):assert classify(token)[0]=='SOURCE_MISSING'
        for token in (b'NaN',b'Inf',b'-Infinity'):assert classify(token)[0]=='INVALID_NONFINITE'
        for token in (b'bad',b'1_000',b'1,2',b'\xff'):assert classify(token)[0]=='INVALID_TOKEN'
        assert classify(b'1.00000000000000000000000000001')[1]!=classify(b'1.00000000000000000000000000002')[1]
        assert value_sha(Decimal('-0'))==value_sha(Decimal('0.00'))
        a=(row('2014-01-01','10'),row('2014-01-02','11'))
        b=(row('2014-01-01','20'),)
        assert pair(a,b,date(2014,1,4))['status']=='PAIR_NOT_ALIGNED'
        assert pair(a,a,date(2014,1,4))['status']=='PAIR_SAME_OBSERVATION'
        missing=(a[0],row('2014-01-02',None,'SOURCE_MISSING'))
        assert state(missing,date(2014,1,4))['status']=='SOURCE_MISSING'
        assert not state(missing,date(2014,1,4))['eligible']
        assert pair(missing,a,date(2014,1,4))['status']=='PAIR_SOURCE_UNUSABLE'
        assert state(a,date(2014,1,1))['status']=='NO_CANONICAL_ROW'
        assert selected(a,date(2014,1,3))==a[0] and selected(a,date(2014,1,4))==a[1]
        for d in (date(2014,1,1),date(2014,1,3),date(2014,1,4),date(2015,1,1),date(2018,12,31)):
            assert verify_prefix(a,d)
        for t in (date(2014,10,24),date(2014,10,25),date(2016,2,28),date(2018,12,30)):
            s=t+timedelta(days=2);available=contract_available_from(t)
            assert available.date()<s and available<datetime.combine(s,time.min,MOSCOW)
            assert available<datetime.combine(s,time(9),MOSCOW)
        assert selected((row('2014-01-02','99'),),date(2014,1,4))!=a[1]  # nonvacuous current-value test
        with patch.object(Path,'read_bytes',side_effect=AssertionError('before numeric grant')):denied(lambda:run(None))
        report=dict(passed=True,synthetic_only=True,actual_CLOSE_numeric_reads=0,network_calls=0,
            other_OHLC_decoded=False,pre2014_or_post2018_CLOSE_decoded=False,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: CBOE DEV CLOSE-only artificial validation; actual CLOSE/network0')


if __name__=='__main__':main()
