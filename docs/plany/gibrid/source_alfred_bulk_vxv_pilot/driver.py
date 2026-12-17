"""Public download form workflow, opaque ZIP metadata only; numeric phase separate."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.parse import urljoin, urlsplit, unquote, parse_qsl
from .contract import URL, payload, form_contract, same_origin, zip_metadata, TOTAL_LIMIT
from .transport import Stop, Transport

ROOT=Path(__file__).resolve().parent


def html_ok(response):
    body=response['body'].lower()
    return (response['status']==200 and 'html' in response['record']['content_type']
        and not any(mark in body for mark in (b'cf-chl-',b'captcha',b'verify you are human',b'access denied')))


def workflow(transport):
    form=transport.request('GET',URL)
    if not html_ok(form): raise Stop('fresh form status/type/challenge')
    metadata=form_contract(form['body'])
    reply=transport.request('POST',URL,data=payload())
    if reply['status']==302:
        location=reply['headers'].get('Location',reply['headers'].get('location'))
        if not location: raise Stop('redirect missing Location')
        target=urljoin(URL,location)
        if not same_origin(target) or target==URL: raise Stop('external/userinfo/fragment/loop redirect')
        decoded=unquote(urlsplit(target).path).lower()
        if '%' in decoded: raise Stop('unresolved encoded action path')
        segments=decoded.replace('.php','').split('/')
        if any(any(word in segment for word in ('save','publish','create','update','delete','login','logout','auth')) for segment in segments):
            raise Stop('redirect is not a read-only artifact route')
        blocked=('save','publish','create','update','delete','login','logout','auth')
        for key,value in parse_qsl(urlsplit(target).query,keep_blank_values=True):
            k,v=unquote(key).lower(),unquote(value).lower()
            if any(w in k for w in blocked) or (k in ('action','operation','op','mode','do','task','command','cmd') and any(w in v for w in blocked)):
                raise Stop('action-like artifact query; no raw values published')
        reply=transport.request('GET',target,artifact=True)
    if reply['status']!=200: raise Stop('artifact status; no retries/other redirects')
    mime=reply['record']['content_type']
    if not any(t in mime for t in ('application/zip','application/x-zip','application/octet-stream')):
        raise Stop('artifact must ZIP; no HTML/CSV fallback')
    output=zip_metadata(reply['body'])
    output.update(form=metadata,artifact_body_sha256=sha256(reply['body']).hexdigest(),
                  artifact_slot=reply['record']['slot'])
    return output


def sealed():
    import subprocess
    review=ROOT.parent/'source_alfred_bulk_vxv_pilot_review/validation.json'
    for path in (ROOT/'PLAN.md',ROOT/'contract.py',ROOT/'transport.py',ROOT/'driver.py',ROOT/'synthetic.py',ROOT/'reference_bindings.json',review):
        relative=str(path.relative_to(ROOT.parents[3]))
        old=subprocess.check_output(['git','show','HEAD:'+relative],cwd=ROOT.parents[3])
        assert path.read_bytes()==old, 'freeze/review required before HTTP'
    verdict=json.loads(review.read_text())
    assert verdict['passed'] is True and verdict['network_calls']==0
    for name in ('contract.py','transport.py','driver.py','synthetic.py','PLAN.md','reference_bindings.json'):
        assert sha256((ROOT/name).read_bytes()).hexdigest()==verdict['primary_sha256'][name]
    bindings=json.loads((ROOT/'reference_bindings.json').read_text())
    for row in bindings['references']:
        assert sha256((ROOT.parents[3]/row['body']).read_bytes()).hexdigest()==row['body_sha256']


def main():
    if '--download-vxv-root-authorized' not in sys.argv:
        raise SystemExit('no HTTP without root flag and committed independent seal; use synthetic module')
    sealed()
    out=ROOT/'download_metadata.json'
    assert not out.exists() and not any((ROOT/'local_raw').glob('*')), 'one attempt only; preserve partial/firstSTOP'
    transport=Transport(ROOT/'local_raw')
    with (ROOT/'local_raw/ATTEMPT_INTENT.json').open('x') as stream:
        json.dump(dict(read_only_download=True,root_authorized_flag=True),stream)
    result=dict(passed=False,numeric_values_parsed=False,source_model_admission=False,predictor_admission=False)
    try:
        result.update(workflow(transport),passed=True,verdict='METADATA_ONLY_WAIT_OFFLINE_PARITY_GRANT')
    except Exception as error:
        result.update(verdict='STOP_NO_RETRY_NO_NUMERIC_PARSE',error_type=type(error).__name__,
                      error_reason=str(error) if isinstance(error,(Stop,AssertionError)) else 'opaque exception')
    finally:
        result.update(requests=transport.log,request_count=len(transport.log),
            this_pilot_observed_body_bytes=transport.total,this_pilot_body_cap=TOTAL_LIMIT,
            unrelated_prior_probe_bytes_not_borrowed=True,dense_recovery_budget_modified=False)
        out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(result['verdict'],result['request_count'],result['this_pilot_observed_body_bytes'])
    if not result['passed']: raise SystemExit(1)


if __name__=='__main__': main()
