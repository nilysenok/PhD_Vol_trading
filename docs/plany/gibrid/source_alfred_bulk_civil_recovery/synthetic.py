"""Artificial old bank/recovery with no real sockets or source observations."""
from pathlib import Path
from types import SimpleNamespace
from hashlib import sha256
import http.cookiejar,json,tempfile,urllib.error
from . import spec
from .engine import run
from .http import Session,sanitized_reason
from .inputs import snapshot,digest
from .journal import once
from ..source_alfred_bulk_civil.synthetic import Opener,carrier,form
from ..source_alfred_bulk_civil.schema import metadata,form as form_check
from ..source_alfred_bulk_civil.engine import save_carrier


def make_old(root,contexts):
    root.mkdir();store=SimpleNamespace(root=root)
    rows={r['batch_id']:r for r in spec.batches()}
    for batch in spec.REUSED:
        row=rows[batch];body=carrier(row['series'],row['vintages'].split(),row['obs_start'],row['obs_end'])
        save_carrier(store,row,dict(body=body),metadata(body,row))
    once(root/'RUN_RESULT.json',dict(transport_metadata_complete=False,carriers=7,derived_keys=896,
        http_attempts=10,observed_body_bytes=648308))
    once(root/'RUN_INTENT.json',dict(synthetic=True));once(root/'budget.json',dict(stop=True,holds={}))
    once(root/'failures/VIXCLS.json',dict(reason='opaque transport failure'))
    once(root/'http_results/VIXCLS_C04_POST.json',dict(status=None,bytes=0,error_type='URLError'))
    for series in spec.SERIES:
        raw=root/'local_raw'/series;raw.mkdir(parents=True)
        body=form() if series=='VXVCLS' else form().replace(b'>Index</option>',b'>Levels</option>')
        (raw/('FORM_'+series+'_GET.body')).write_bytes(body)
        once(root/'results'/('FORM_'+series+'.json'),dict(passed=True,metadata=form_check(body,series),
            request=dict(body_sha256=sha256(body).hexdigest())))
        if contexts:
            jar=http.cookiejar.MozillaCookieJar(str(raw/'anonymous_cookies.txt'))
            jar.save(ignore_discard=True,ignore_expires=True)


def main():
    assert spec.TOTAL_CAP==2*spec.FORM_RESERVE+21*spec.BATCH_RESERVE
    assert len(spec.remaining())==21
    for contexts,fail in ((True,False),(False,False),(True,True)):
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/'old';make_old(old,contexts);binding=snapshot(old)
            target=Path(directory)/'new'
            def factory(s,store,stop):return Session(s,store,stop,Opener(fail=fail and s=='VIXCLS'))
            result=run(target,binding,dict(synthetic=True),factory,old)
            assert snapshot(old)==binding
            assert result['reused_carriers']==7 and result['http_attempts']<=54
            assert result['observed_body_bytes']<=12744416
            if not fail:
                assert result['transport_metadata_complete'] and result['carriers']==28 and result['derived_keys']==3334
                assert result['new_http_attempts']==(21 if contexts else 23)
                retry=json.loads((target/'RETRY_OUTCOME.json').read_text());assert retry['status']=='ACCEPTED'
                assert retry['previous_failure_result_sha256']==binding['http_results/VIXCLS_C04_POST.json']
                for batch in spec.REUSED:
                    assert digest(target/'results'/(batch+'.json'))==binding['results/'+batch+'.json']
                intent=json.loads((target/'intents/VIXCLS_C04.json').read_text());assert intent['attempt_number']==2
            else:assert not result['transport_metadata_complete']
            try:run(target,binding,{},factory,old)
            except FileExistsError:pass
            else:raise AssertionError('no automatic recovery reentry')
            (old/'unexpected.tmp').write_bytes(b'')
            assert snapshot(old)!=binding,'exact old file set must change'
    reason=sanitized_reason(urllib.error.URLError(OSError(61,'synthetic hostname secret')))
    assert reason['errno']==61 and 'secret' not in json.dumps(reason)
    text=sanitized_reason(urllib.error.URLError('synthetic sensitive URL'))
    assert 'reason_text_sha256' in text and 'sensitive' not in json.dumps(text)
    print('PASS: recovery7reused/21new/oneC04retry/contextrestored-or-fresh/no-reentry/oldseal/sanitizedreason; HTTP0/numeric0')


if __name__=='__main__':main()
