"""Literal independent forensic prefixes; requires separate root diagnostic grant."""
from pathlib import Path
from datetime import date,timedelta
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
from unittest.mock import patch
import csv,json,re,socket,argparse
from ..source_alfred_bulk_civil_forensic_v2 import admission as A
HERE=Path(__file__).resolve().parent


def raw_rows(data,header,start,end):
    parsed=list(csv.reader(data.decode('utf-8-sig').splitlines()));assert parsed and parsed[0]==header
    out={};previous=None
    for row in parsed[1:]:
        assert len(row)==len(header);observed=date.fromisoformat(row[0])
        assert start<=str(observed)<=end and observed not in out and (previous is None or observed>previous)
        previous=observed;out[observed]=tuple(row[1:])
    return out


def literal_hash(value):
    sign,digits,exponent=value.as_tuple();digits=list(digits)
    while len(digits)>1 and digits[-1]==0:digits.pop();exponent+=1
    if not any(digits):sign,digits,exponent=0,[0],0
    return sha256(json.dumps([sign,digits,exponent],separators=(',',':')).encode()).hexdigest()


def literal_comparison(bank,solo):
    assert set(solo)<=set(bank);details=[]
    for key in sorted(solo):
        a,b=bank[key],solo[key];left=sorted(a.keys()-b.keys());right=sorted(b.keys()-a.keys())
        changed=[d for d in sorted(a.keys()&b.keys()) if a[d]!=b[d]]
        details.append(dict(series=key[0],vintage=key[1],bank_finite_dates=len(a),solo_finite_dates=len(b),
            bank_only_dates=[dict(date=d,value_sha256=literal_hash(a[d])) for d in left],
            solo_only_dates=[dict(date=d,value_sha256=literal_hash(b[d])) for d in right],
            value_mismatches=[dict(date=d,bank_value_sha256=literal_hash(a[d]),solo_value_sha256=literal_hash(b[d])) for d in changed],
            equal_common_dates=len(a.keys()&b.keys())-len(changed),support_equal=not(left or right),values_on_common_equal=not changed))
    return dict(compared_keys=len(details),support_mismatch_keys=sum(not d['support_equal'] for d in details),
        value_mismatch_keys=sum(not d['values_on_common_equal'] for d in details),
        any_mismatch_keys=sum(not(d['support_equal'] and d['values_on_common_equal']) for d in details),
        bank_only_dates=sum(len(d['bank_only_dates']) for d in details),solo_only_dates=sum(len(d['solo_only_dates']) for d in details),
        value_mismatch_dates=sum(len(d['value_mismatches']) for d in details),equal_common_dates=sum(d['equal_common_dates'] for d in details),
        details=details,no_first_mismatch_abort=True,no_tolerance=True,no_fill=True,raw_values_exposed=False)


def verify(grant_path):
    grant=A.authorize(grant_path);bank=json.loads(A.BANK.read_text());v2=json.loads(A.V2.read_text())
    plan=A.BASE/'source_alfred_bulk_civil_plan'
    with (plan/'BATCHES.csv').open() as stream:rows=list(csv.DictReader(stream))
    records={r['batch_id']:r for r in bank['carriers']};blobs={};solos={}
    for r in bank['carriers']+v2['records']:
        record=A.REPO/r['record'];assert sha256(record.read_bytes()).hexdigest()==r['record_sha256']
        body=(A.REPO/r['body']).read_bytes();assert sha256(body).hexdigest()==r['body_sha256']
        if 'batch_id' in r:blobs[r['batch_id']]=body
        else:solos[r['key']]=body
    raw={};future=[]
    for row in rows:
        batch=row['batch_id'];record=json.loads((A.REPO/records[batch]['record']).read_text());meta=record['metadata']
        with ZipFile(BytesIO(blobs[batch])) as archive:data=archive.read(meta['data_member'])
        assert sha256(data).hexdigest()==meta['member_sha256'][meta['data_member']]
        points=raw_rows(data,meta['header'],row['obs_start'],row['obs_end']);order=row['vintages'].split()
        assert meta['vintage_order']==order
        for index,D in enumerate(order):
            key=(row['series'],D);start=str(date.fromisoformat(D)-timedelta(days=21));assert key not in raw
            raw[key]={}
            for day,values in points.items():
                token=values[index]
                if str(day)>D:
                    if token not in ('','.'):
                        category='NUMBER_LIKE_STRING' if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token) else 'OTHER_RAW_STRING'
                        future.append(dict(batch_id=batch,series=row['series'],vintage=D,observation_date=str(day),
                            token_category=category,raw_token_sha256=sha256(token.encode()).hexdigest()))
                elif start<=str(day) and token not in ('','.'):raw[key][str(day)]=token
    diag=json.loads(A.DIAG.read_text());original=[c for b in diag['batches'] for c in b['details']]
    signature=lambda x:(x['batch_id'],x['vintage'],x['observation_date'],x['raw_token_sha256'])
    assert sorted(map(signature,future))==sorted(map(signature,original)) and len(future)==6
    raw_solo={}
    for r in v2['records']:
        D=r['vintage'];assert r['start']==str(date.fromisoformat(D)-timedelta(days=21)) and r['end']==D
        points=raw_rows(solos[r['key']],['observation_date',r['series']+'_'+D.replace('-','')],r['start'],D)
        key=(r['series'],D);assert key not in raw_solo
        raw_solo[key]={str(d):values[0] for d,values in points.items() if values[0] not in ('','.')}

    assert len(raw)==3334 and len(raw_solo)==990
    calls=0
    def parse(maps):
        nonlocal calls
        result={}
        for key,points in maps.items():
            result[key]={}
            for d,token in points.items():
                value=Decimal(token);calls+=1;assert value.is_finite();result[key][d]=value
        return result
    finite,solo=parse(raw),parse(raw_solo)
    comparison=literal_comparison(finite,solo)
    prefixes=[]
    for (series,D),points in sorted(finite.items()):
        representation=[[d,list(value.as_tuple())] for d,value in sorted(points.items())]
        prefixes.append(dict(series=series,vintage=D,finite_dates=len(points),
            finite_prefix_sha256=sha256(json.dumps(representation).encode()).hexdigest()))
    primary_path=A.HERE/'ACTUAL_ALL990_DIAGNOSTIC.json';primary=json.loads(primary_path.read_text())
    assert primary['forensic_prefix_equality']==(comparison['any_mismatch_keys']==0) and primary['forensic_only'] is True
    assert primary['all990_comparison']==comparison
    assert primary['wholebank_passed'] is False and primary['original_future_criterion_passed'] is False
    assert primary['keys']==3334 and primary['V2_full_map_compared']==990
    assert primary['prefix_audit']==prefixes and primary['future_trace']==future
    assert primary['production_states_emitted']==0
    assert primary['source_model_admission'] is False and primary['predictor_admission'] is False
    stop=json.loads(A.STOP.read_text());assert stop['passed'] is False and stop['numeric_conversion_phase_reached'] is False
    return dict(passed=True,forensic_only=True,keys=3334,full_reference_maps_compared=990,all_reference_maps_equal=comparison['any_mismatch_keys']==0,
        independent_Decimal_calls=calls,future_nonmissing_retained=6,future_tokens_converted=0,
        prefix_fingerprints_equal=True,comparison_counts={k:v for k,v in comparison.items() if k!='details'},wholebank_passed=False,original_future_criterion_passed=False,
        source_semantic_admission=False,source_model_admission=False,predictor_admission=False,
        production_states_emitted=0,network_calls=0,RussianY_or_forecast_reads=0,
        primary_result_sha256=sha256(primary_path.read_bytes()).hexdigest(),
        original_stop_sha256=grant['original_stop_sha256'],code_digest=A.code_digest())


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--grant',type=Path,required=True);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline diagnostic only')):result=verify(args.grant)
    output=HERE/'actual_validation.json'
    if args.check:assert json.loads(output.read_text())==result
    else:
        assert not output.exists(),'preserve first independent forensic result'
        output.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent literal forensic-prefix certificate; wholebank/source gates remain FALSE')
