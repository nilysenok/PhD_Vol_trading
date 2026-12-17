"""One continuation POST in saved anonymous context; never issues a new form GET."""
from hashlib import sha256
import http.cookiejar,json,shutil,subprocess,sys
from pathlib import Path
from urllib.parse import urljoin,urlsplit,unquote,parse_qsl
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.contract import URL,payload,form_contract,zip_metadata,same_origin,TOTAL_LIMIT
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.transport import Transport,Stop

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'source_alfred_bulk_vxv_pilot'
REPO=ROOT.parents[3]


def inputs():
    b=json.loads((ROOT.parent/'source_alfred_bulk_vxv_label/input_bindings.json').read_text())
    raw=(OLD/'download_metadata.json').read_bytes();old=json.loads(raw)
    assert sha256(raw).hexdigest()==b['first_stop_sha256']
    assert old['passed'] is False and old['request_count']==1 and old['requests'][0]['method']=='GET'
    assert old['error_reason']=='required public mode/label drift'
    body=(OLD/'local_raw/1.body').read_bytes();assert sha256(body).hexdigest()==b['html_sha256']
    form_contract(body)
    assert old['this_pilot_observed_body_bytes']==sum(r['bytes'] for r in old['requests'])==282102
    return old,b


def restore(transport,cookie):
    if not cookie.is_file() or cookie.is_symlink():raise Stop('PRIVATE_CONTEXT_UNAVAILABLE')
    target=Path(transport.jar.filename)
    if target.exists():raise Stop('PRIVATE_CONTEXT_TARGET_EXISTS')
    shutil.copyfile(cookie,target)
    try:
        all_cookies=http.cookiejar.MozillaCookieJar(str(target));all_cookies.load(ignore_discard=True,ignore_expires=True)
        transport.jar.load(ignore_discard=True,ignore_expires=False)
    except Exception:raise Stop('PRIVATE_CONTEXT_UNREADABLE') from None
    if len(all_cookies)!=len(transport.jar):raise Stop('PRIVATE_CONTEXT_EXPIRED_OR_PARTIAL')
    return dict(anonymous_cookie_context_restored=True)  # no values/names/key material


def post(transport):
    reply=transport.request('POST',URL,data=payload())
    if reply['status']==302:
        location=reply['headers'].get('Location',reply['headers'].get('location'));assert location
        target=urljoin(URL,location)
        assert same_origin(target) and target!=URL
        decoded=unquote(urlsplit(target).path).lower();assert '%' not in decoded
        blocked=('save','publish','create','update','delete','login','logout','auth')
        assert not any(w in segment for segment in decoded.split('/') for w in blocked)
        for k,v in parse_qsl(urlsplit(target).query,keep_blank_values=True):
            k,v=unquote(k).lower(),unquote(v).lower()
            assert not(any(w in k for w in blocked) or (k in ('action','operation','op','mode','do','task','command','cmd') and any(w in v for w in blocked)))
        reply=transport.request('GET',target,artifact=True)
    assert reply['status']==200
    assert any(t in reply['record']['content_type'] for t in ('application/zip','application/x-zip','application/octet-stream'))
    result=zip_metadata(reply['body'])
    result.update(artifact_slot=reply['record']['slot'],artifact_body_sha256=sha256(reply['body']).hexdigest())
    return result


def sealed():
    dependencies=(OLD/'contract.py',OLD/'transport.py',ROOT.parent/'source_alfred_bulk_vxv_label/input_bindings.json')
    review=ROOT.parent/'source_alfred_bulk_vxv_resume_review/validation.json'
    for path in (ROOT/'PLAN.md',ROOT/'driver.py',ROOT/'synthetic.py',review,*dependencies):
        assert path.read_bytes()==subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(REPO))],cwd=REPO)
    validation=json.loads(review.read_text());assert validation['passed'] and validation['network_calls']==0
    for path in (ROOT/'PLAN.md',ROOT/'driver.py',ROOT/'synthetic.py',*dependencies):
        assert sha256(path.read_bytes()).hexdigest()==validation['source_sha256'][str(path.relative_to(REPO))]


def main():
    if '--resume-post-root-authorized' not in sys.argv:
        raise SystemExit('no POST without explicit resume root flag + committed review')
    sealed();old,binding=inputs()
    assert not (ROOT/'INTENT.json').exists() and not (ROOT/'resume_metadata.json').exists()
    assert not any((ROOT/'local_raw').glob('*')),'preserve prior/orphan resume evidence'
    with (ROOT/'INTENT.json').open('x') as out:
        json.dump(dict(old_get_sha256=binding['html_sha256'],old_STOP_sha256=binding['first_stop_sha256'],
            payload_sha256=sha256(payload()).hexdigest(),new_form_GETs=0,max_new_requests=2),out,sort_keys=True,indent=2)
    transport=Transport(ROOT/'local_raw')
    transport.log=[dict(old['requests'][0],evidence_kind='REFERENCE_OLD_GET_NOT_REISSUED')]
    transport.total=old['this_pilot_observed_body_bytes']
    result=dict(passed=False,numeric_values_parsed=False,source_model_admission=False,predictor_admission=False)
    try:
        result.update(restore(transport,OLD/'local_raw/anonymous_cookies.txt'))
        result.update(post(transport),passed=True,verdict='METADATA_ONLY_WAIT_SEPARATE_PARITY_GRANT')
    except Exception as error:
        result.update(verdict='STOP_NO_RETRY_NO_FRESH_GET',error_type=type(error).__name__,
            reason=str(error) if isinstance(error,(Stop,AssertionError)) else 'opaque exception')
    result.update(requests=transport.log,request_count_total=len(transport.log),new_HTTP_requests=len(transport.log)-1,
        old_GET_count=1,old_GET_bytes=282102,aggregate_observed_body_bytes=transport.total,aggregate_cap=TOTAL_LIMIT,
        original_STOP_sha256=binding['first_stop_sha256'],original_STOP_retained=True)
    assert sha256((OLD/'download_metadata.json').read_bytes()).hexdigest()==binding['first_stop_sha256']
    with (ROOT/'resume_metadata.json').open('x') as out:json.dump(result,out,sort_keys=True,indent=2)
    print(result['verdict'],result['new_HTTP_requests'],result['aggregate_observed_body_bytes'])
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
