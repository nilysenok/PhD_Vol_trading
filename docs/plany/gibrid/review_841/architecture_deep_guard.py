"""Independent fixed-deep841 audit, same completed QUALITY authority."""
import json
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=ROOT/'deep_841/diagnostics'


def digest(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):value.update(chunk)
    return value.hexdigest()


def authorize(args):
    if not args.deep_root_authorized:raise ValueError('INDEPENDENT841_DEEP_NOT_GRANTED')
    from models_v2.gl3v.gibrid.options_quality_guard841 import preflight,AUTH,OUT as quality_out
    from models_v2.gl3v.gibrid.a1_input840 import frozen
    permit,heads,identity,lineage=preflight()
    prep_path=HERE/'architecture_DEEP_PREPARATION.json';frozen(prep_path)
    for relative,sha in json.loads(prep_path.read_text())['source_sha256'].items():
        path=ROOT/relative;frozen(path);assert digest(path)==sha
    lock=ROOT/'deep_841/IO_CODE_LOCK.json';quality_receipt=quality_out/'QUALITY_RECEIPT.json'
    for path,sha in ((AUTH,args.quality_auth_sha256),(quality_receipt,args.quality_receipt_sha256),(lock,args.io_lock_sha256),(OUT/'DEEP_RECEIPT.json',args.receipt_sha256)):
        frozen(path);assert sha and digest(path)==sha
    io=json.loads(lock.read_text());auth=json.loads(AUTH.read_text())
    assert auth['deep_allowed'] is True and auth['deep_scope']=='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY'
    assert auth['deep_plan_sha256']==digest(ROOT/'prospective_841/DEEP_PLAN.md')
    for relative,sha in io['files'].items():frozen(ROOT.parents[2]/relative);assert digest(ROOT.parents[2]/relative)==sha
    receipt=json.loads(quality_receipt.read_text());assert receipt['permit']==permit and receipt['ledger_rows']==1296 and receipt['counter_after']==228542
    exposures=quality_out/'EXPOSURE.jsonl';assert digest(exposures)==receipt['exposure_sha256']==io['quality_exposure_sha256']
    assert io['same_quality_auth_sha256']==digest(AUTH) and io['quality_receipt_sha256']==digest(quality_receipt)
    for name,sha in receipt['outputs_sha256'].items():assert digest(quality_out/name)==sha
    for sources in lineage.get('records',{}).values():
        native=sources['civil_native'];assert digest(ROOT/native['path'])==native['sha256']
    exposure=[json.loads(line) for line in exposures.read_text().splitlines()];assert [r['key'] for r in exposure]==sorted(heads)
    deep=json.loads((OUT/'DEEP_RECEIPT.json').read_text());assert deep['scope']=='OPTIONS841_FIXED_DEEP_DIAGNOSTICS_ONLY' and deep['files']==54 and deep['keys']==sorted(heads)
    for k in ('extra_fits','new_forecasts','extra_quality_candidates','significance_computed','final_panels_read'):assert deep[k]==0
    assert deep['admission_gate_changed'] is False and deep['raw_H_moments_pooled'] is False
    assert deep['evidence']['same_quality_permit']==permit
    assert deep['evidence']['same_quality_auth_sha256']==digest(AUTH) and deep['evidence']['quality_receipt_sha256']==digest(quality_receipt)
    assert set(deep['outputs_sha256'])=={key+'.npz' for key in heads}|{'summary.npz'}
    assert {p.name for p in OUT.iterdir()}==set(deep['outputs_sha256'])|{'RUN_INTENT.json','DEEP_RECEIPT.json'}
    assert json.loads((OUT/'RUN_INTENT.json').read_text())==deep['evidence']
    for name,sha in deep['outputs_sha256'].items():assert digest(OUT/name)==sha
    return deep,heads,lineage,{r['key']:r for r in exposure}
