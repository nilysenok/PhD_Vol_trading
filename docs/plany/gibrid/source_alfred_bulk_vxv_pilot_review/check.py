"""Independent bulk pilot preparation only. Network and numeric quote parsing absent."""
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs,urlsplit
import csv,hashlib,json,socket,sys
from .pure import run as pure
from .transport_check import run as transport
from .guard_check import run as guards,NAMES
from ..source_alfred_bulk_vxv_pilot import contract as C,driver as D,synthetic as P
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[3]


def references():
    m=json.loads((D.ROOT/'reference_bindings.json').read_text())
    assert m['metadata_only'] is True and m['numeric_values_read'] is False
    assert m['source_model_admission'] is False and len(m['references'])==2
    for r in m['references']:
        body=REPO/r['body'];metadata=REPO/r['source_metadata']
        assert hashlib.sha256(body.read_bytes()).hexdigest()==r['body_sha256']
        assert hashlib.sha256(metadata.read_bytes()).hexdigest()==r['source_metadata_sha256']
        source=json.loads(metadata.read_text());assert source['status_kind']=='ACCEPTED'
        assert source['series']=='VXVCLS' and source['vintage']==r['vintage']
        assert source['requested_url']==source['final_url'] and source['status']==200
        query=parse_qs(urlsplit(source['requested_url']).query)
        assert query=={'id':['VXVCLS'],'vintage_date':[r['vintage']],'cosd':[r['observation_start']],'coed':[r['observation_end']]}
        first=body.read_bytes().partition(b'\n')[0].decode('utf-8-sig').rstrip('\r')
        assert next(csv.reader([first]))==['observation_date','VXVCLS_'+r['vintage'].replace('-','')]
    assert {r['vintage'] for r in m['references']}==set(C.VINTAGES)
    return dict(passed=True,single_csv_refs=2,body_metadata_hashes=True,CSV_rows_parsed=False)


def verify():
    calls=[];before=(D.ROOT/'local_raw').exists()
    def no_socket(*args,**kwargs):calls.append(1);raise AssertionError('no HTTP/network in preparation review')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();t=transport();g=guards();refs=references()
        f=json.loads((HERE.parent/'source_alfred_bulk_pilot_review/schema_validation.json').read_text())
        assert f['passed'] and f['schema_only'] and f['numeric_values_parsed'] is False
        P.main();assert not calls
    assert (D.ROOT/'local_raw').exists()==before
    assert (C.FORM_LIMIT,C.ZIP_LIMIT,C.REDIRECT_LIMIT,C.UNZIP_LIMIT,C.MEMBER_LIMIT,C.TOTAL_LIMIT)==(500000,512000,16384,5000000,8,1028387)
    return dict(passed=True,preparation_only=True,network_calls=0,network_collection_authorized=False,
        numeric_values_parsed=False,source_model_admission=False,predictor_admission=False,final_admission=False,
        anonymous_POST_transport_verified=False,shared_VIX_UI_schema_evidence=dict(passed=f['passed'],schema_only=True,VXV_fresh_form_still_required=True),pure=p,transport=t,guards=g,references=refs,
        maximum_HTTP_requests=3,maximum_observed_body_bytes=C.TOTAL_LIMIT,
        old_V2_budget_unchanged=True,root_explicit_entry_required=True,
        primary_sha256={n:hashlib.sha256((D.ROOT/n).read_bytes()).hexdigest() for n in NAMES})


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent bulk preparation; HTTP0/numeric0; root committed entry remains required')
