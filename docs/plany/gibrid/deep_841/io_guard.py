"""Frozen841 deep caller under SAME completed QUALITY purpose; metadata first."""
import json
from pathlib import Path
from models_v2.gl3v.gibrid.a1_input840 import REPO,ROOT,digest,frozen

HERE=ROOT/'deep_841';OUT=HERE/'diagnostics';LOCK=HERE/'IO_CODE_LOCK.json'
PURE=HERE/'CODE_LOCK.json';PURE_REVIEW=ROOT/'review_841/REVIEW_DEEP_VALIDATION.json'
REVIEW=ROOT/'review_841/REVIEW_DEEP_IO_VALIDATION.json'


def gates(lock,review,pure,auth,quality_sha,receipt_sha,exposure_sha):
    if not (lock['scope']=='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY' and
        review['passed'] is True and review['preparation_only'] is True and
        review['io_code_lock_sha256']==digest(LOCK) and
        review['pure_code_lock_sha256']==digest(PURE) and pure['passed'] is True and
        pure['preparation_only'] is True and pure['code_lock_sha256']==digest(PURE)):
        raise ValueError('841_DEEP_INDEPENDENT_CODE_BINDING')
    for field,value in (('same_quality_auth_sha256',quality_sha),('quality_receipt_sha256',receipt_sha),
                        ('quality_exposure_sha256',exposure_sha)):
        if not (lock[field]==review[field]==value):raise ValueError('841_DEEP_SAME_RELEASE_BINDING:'+field)
    if not (auth['deep_allowed'] is True and auth['deep_scope']=='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY' and
        auth['deep_plan_sha256']==digest(ROOT/'prospective_841/DEEP_PLAN.md')):
        raise ValueError('841_DEEP_NOT_IN_SAME_QUALITY_GRANT')
    for proof in (review,pure):
        if any(proof.get(k,0) for k in ('actual_source_reads','actual_HEAD_reads','actual_input_reads',
            'actual_Y_reads','actual_loss_reads','extra_fits','new_forecasts')):
            raise ValueError('841_DEEP_PREPARATION_SCOPE')


def receipt_gate(receipt,permit,exposure,keys):
    if not (receipt['scope']=='OPTIONS841_DEV_QUALITY_ONLY' and receipt['permit']==permit and
        receipt['counter_before']==227246 and receipt['counter_after']==228542 and
        receipt['ledger_rows']==1296 and receipt['significance_computed']==0 and
        receipt['final_panels_read']==0 and len(exposure)==54 and [r['key'] for r in exposure]==sorted(keys)):
        raise ValueError('841_DEEP_REQUIRES_EXACT_COMPLETED_QUALITY54')
    for number,row in enumerate(exposure,1):
        if row['ledger_rows']!=24 or row['counter_after']!=227246+24*number:
            raise ValueError('841_DEEP_EXPOSURE_COUNTER')


def preflight(caller):
    for path in (LOCK,PURE,PURE_REVIEW,REVIEW):frozen(path)
    lock,review,pure=(json.loads(p.read_text()) for p in (LOCK,REVIEW,PURE_REVIEW))
    for relative,sha in lock['files'].items():
        path=REPO/relative;frozen(path)
        if digest(path)!=sha:raise ValueError('841_DEEP_CALLER_CHANGED:'+relative)
    if str(Path(caller).resolve().relative_to(REPO)) not in lock['files']:
        raise ValueError('841_DEEP_CALLER_NOT_LOCKED')
    from models_v2.gl3v.gibrid.options_quality_guard841 import preflight as quality,AUTH,OUT as quality_out
    permit,heads,identity,lineage=quality() # Own IOlock binds caller; immutable QUAL33 is unchanged.
    receipt_path,exposure_path=quality_out/'QUALITY_RECEIPT.json',quality_out/'EXPOSURE.jsonl'
    for path in (receipt_path,exposure_path):frozen(path)
    gates(lock,review,pure,json.loads(AUTH.read_text()),digest(AUTH),digest(receipt_path),digest(exposure_path))
    receipt=json.loads(receipt_path.read_text())
    exposure=[json.loads(line) for line in exposure_path.read_text().splitlines()]
    receipt_gate(receipt,permit,exposure,heads)
    if digest(exposure_path)!=receipt['exposure_sha256']:
        raise ValueError('841_DEEP_EXPOSURE_CHANGED')
    if set(receipt['outputs_sha256'])!={'ledger.csv','groups.csv','days.csv','decision.csv'}:
        raise ValueError('841_DEEP_QUALITY_OUTPUT_SET')
    for name,sha in receipt['outputs_sha256'].items():
        if digest(quality_out/name)!=sha:raise ValueError('841_DEEP_QUALITY_OUTPUT_CHANGED:'+name)
    evidence=dict(scope='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY',same_quality_permit=permit,
        same_quality_auth_sha256=digest(AUTH),quality_receipt_sha256=digest(receipt_path),
        quality_exposure_sha256=digest(exposure_path),quality_outputs_sha256=receipt['outputs_sha256'],
        io_code_lock_sha256=digest(LOCK),io_review_sha256=digest(REVIEW),
        pure_code_lock_sha256=digest(PURE),pure_review_sha256=digest(PURE_REVIEW))
    return evidence,heads,identity,lineage,{r['key']:r for r in exposure}
