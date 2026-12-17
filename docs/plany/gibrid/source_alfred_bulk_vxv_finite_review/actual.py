"""Literal independent two-window finite certificate; root-authorized source-only."""
from pathlib import Path
from datetime import date,timedelta
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
from unittest.mock import patch
import csv,json,socket,sys
from ..source_alfred_bulk_vxv_finite import admission as A
HERE=Path(__file__).resolve().parent


def raw(data,width,start,end,expected):
    rows=list(csv.reader(data.decode('utf-8-sig').splitlines()))
    assert rows and rows[0]==expected
    points={};previous=None
    for row in rows[1:]:
        assert len(row)==width
        d=date.fromisoformat(row[0]);assert start<=str(d)<=end and d not in points
        assert previous is None or d>previous
        previous=d;points[d]=tuple(row[1:])
    return points


def state(points,vintage):
    at=max(points) if points else None;D=date.fromisoformat(vintage)
    return dict(api_version='LAST_FINITE21_V1',vintage=vintage,known=at is not None,
        status='KNOWN_FINITE' if at else 'NO_FINITE_IN_WINDOW',value=points[at] if at else None,
        observation_date=str(at) if at else None,age_at_vintage_days=(D-at).days if at else None)


def verify():
    # The same frozen grant/commit/input identities are checked before any value body.
    grant=A.authorize(A.HERE/'ROOT_FINITE_GRANT.json')
    original_before=A.P.sha((A.BASE/'source_alfred_bulk_parity/ACTUAL_PARITY_RESULT.json'))
    bindings=json.loads(A.BINDINGS.read_text())['references']
    assert len(bindings)==2 and {r['vintage'] for r in bindings}=={'2014-06-07','2018-01-03'}
    bodies={}
    for r in bindings:
        m=A.P.REPO/r['source_metadata'];assert A.P.sha(m)==r['source_metadata_sha256']
        info=json.loads(m.read_text());assert info['status_kind']=='ACCEPTED' and info['series']=='VXVCLS' and info['vintage']==r['vintage']
        b=(A.P.REPO/r['body']).read_bytes();assert sha256(b).hexdigest()==r['body_sha256'];bodies[r['vintage']]=b
    blob=A.ZIP.read_bytes();assert sha256(blob).hexdigest()==grant['zip_sha256']
    with ZipFile(BytesIO(blob)) as z:
        assert set(z.namelist())=={'README.txt','vintages_starting_2014-06-07.csv'}
        data=z.read('vintages_starting_2014-06-07.csv')
    header=['observation_date','VXVCLS_20140607','VXVCLS_20180103'];order=['2014-06-07','2018-01-03']
    bulk=raw(data,3,'2014-05-17','2018-01-03',header)
    for day,values in bulk.items():
        for D,value in zip(order,values):
            if str(day)>D:assert value in ('','.'),'future nonmissing before Decimal'
    paired={};trace=[]
    # Every old-window SHA/date/header/support geometry is complete before Decimal.
    for r in bindings:
        D=r['vintage'];assert r['observation_end']==D and r['observation_start']==str(date.fromisoformat(D)-timedelta(days=21))
        source=raw(bodies[D],2,r['observation_start'],D,['observation_date','VXVCLS_'+D.replace('-','')])
        left={d:v[order.index(D)] for d,v in bulk.items() if r['observation_start']<=str(d)<=D}
        right={d:v[0] for d,v in source.items()}
        dl={d for d,v in left.items() if v not in ('','.')};dr={d for d,v in right.items() if v not in ('','.')}
        assert dl==dr,(D,'finite date-set mismatch')
        for day in sorted(left.keys()|right.keys()):
            def status(rows):
                if day not in rows:return dict(status='ABSENT_ROW')
                if rows[day] in ('','.'):return dict(status='CELL_MISSING_TOKEN',raw_token=rows[day])
                return dict(status='PRESENT_NUMERIC_CANDIDATE')
            a,b=status(left),status(right)
            if a['status']!='PRESENT_NUMERIC_CANDIDATE' or b['status']!='PRESENT_NUMERIC_CANDIDATE':
                trace.append(dict(vintage=D,observation_date=str(day),bulk=a,solo=b,raw_status_equal=a==b))
        paired[D]=(r,left,right,sorted(dl))
    summary=[];numeric_calls=0
    for D,(r,left,right,dates) in paired.items():
        maps=[]
        for rows in (left,right):
            finite={}
            for day in dates:
                value=Decimal(rows[day]);numeric_calls+=1;assert value.is_finite();finite[day]=value
            maps.append(finite)
        assert maps[0]==maps[1],(D,'exact Decimal map mismatch')
        ps,pt=state(maps[0],D),state(maps[1],D);assert ps==pt
        summary.append(dict(vintage=D,full_window=[r['observation_start'],D],finite_dates=len(dates),
            bulk_raw_rows=len(left),solo_raw_rows=len(right),projection_status=ps['status'],
            observation_date=ps['observation_date'],age_at_vintage_days=ps['age_at_vintage_days']))
    outcome=A.HERE/'ACTUAL_FINITE_CERTIFICATE.json';primary=json.loads(outcome.read_text())
    assert primary['passed'] is True and primary['strict_grid_parity'] is False
    assert primary['reference_windows']==summary and primary['raw_missing_trace']==trace
    assert primary['numeric_decimal_calls']==4*sum(r['finite_dates'] for r in summary)
    assert primary['selected_state_api_equal'] and primary['source_model_admission'] is False and primary['predictor_admission'] is False
    original=json.loads((A.BASE/'source_alfred_bulk_parity/ACTUAL_PARITY_RESULT.json').read_text());assert original['passed'] is False and original['numeric_decimal_calls']==0
    assert A.P.sha((A.BASE/'source_alfred_bulk_parity/ACTUAL_PARITY_RESULT.json'))==original_before
    return dict(passed=True,actual_source_only=True,reference_windows=summary,raw_missing_trace=trace,
        independent_Decimal_calls=numeric_calls,primary_Decimal_calls=primary['numeric_decimal_calls'],
        exact_finite_maps_equal=True,selected_states_equal=True,full_reference_windows=True,
        original_strict_FALSE_preserved=True,original_strict_sha256=original_before,
        primary_result_sha256=A.P.sha(outcome),ZIP_sha256=grant['zip_sha256'],code_digest=A.code_digest(),
        source_model_admission=False,predictor_admission=False,network_requests=0,RussianY_or_forecast_reads=0,
        outside_reference_numeric_values_parsed=False)


if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline source-only')):result=verify()
    p=HERE/'actual_validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists(),'preserve first independent actual result'
        p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent literal finite certificate; strictFALSE/model/source gates unchanged')
