"""Frozen isolated45 launcher. Default PLAN ONLY; no imports/models/data without GO."""
import argparse,contextlib,hashlib,json,sys,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=Path('/tmp/trend45_run')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def input_stats(m):
    for path,expected in m['precount_input_stat_after'].items():
        v=Path(path).stat();got={'size':v.st_size,'mtime_ns':v.st_mtime_ns,'ctime_ns':v.st_ctime_ns,'inode':v.st_ino,'device':v.st_dev}
        if got!=expected:raise RuntimeError('Accepted pre-count input changed: '+path)
def frozen(m):
    for p,h in m['frozen'].items():
        if sha(p)!=h:raise RuntimeError('Frozen bytes changed: '+p)
def allow_filters(filters):
    from datetime import date,datetime
    import re
    if not isinstance(filters,(list,tuple)) or not filters:raise PermissionError('Missing Arrow train bound')
    branches=[filters] if isinstance(filters[0],tuple) else filters
    for branch in branches:
        if not isinstance(branch,(list,tuple)) or not branch:raise PermissionError('Malformed DNF')
        good=False
        for item in branch:
            if not isinstance(item,tuple) or len(item)!=3:raise PermissionError('Malformed Arrow predicate')
            key,op,val=item
            if not isinstance(key,str) or op not in ('<','<=','>','>=','==','!=','in','not in'):raise PermissionError('Invalid Arrow predicate')
            if key not in ('date','datetime','begin') or op not in ('<','<='):continue
            if not isinstance(val,(str,date,datetime)):raise PermissionError('Invalid upper-bound type')
            text=val if isinstance(val,str) else val.isoformat()
            if re.search(r'\.\d{7,}',text):raise PermissionError('Sub-microsecond upper bound rejected, never truncated')
            try:bound=datetime.fromisoformat(text)
            except (TypeError,ValueError) as e:raise PermissionError('Invalid upper-bound timestamp') from e
            if bound.tzinfo is not None:raise PermissionError('Ambiguous timezone bound')
            if op=='<' and bound<=datetime(2021,12,31):good=True
            if op=='<=' and bound<=datetime(2021,12,30,23,59,59,999999):good=True
        if not good:raise PermissionError('Unbounded Arrow DNF branch')
def main():
    p=argparse.ArgumentParser();p.add_argument('--go',action='store_true');p.add_argument('--manifest-sha');p.add_argument('--unit-acceptance');p.add_argument('--unit-acceptance-sha')
    phases=p.add_mutually_exclusive_group();phases.add_argument('--smoke-only',action='store_true');phases.add_argument('--controls-only',action='store_true');phases.add_argument('--run24',action='store_true')
    p.add_argument('--prior-receipt');p.add_argument('--prior-receipt-sha');a=p.parse_args()
    if not a.go:print('PLAN ONLY. No scientific imports/data/models. Await units acceptance AND separate stage GO.');return
    stage='smoke' if a.smoke_only else ('controls' if a.controls_only else ('run24' if a.run24 else None))
    if stage is None:raise SystemExit('Choose exactly one explicit stage')
    if a.manifest_sha!=sha(HERE/'MANIFEST.json'):raise SystemExit('Manifest SHA mismatch')
    manifest=json.loads((HERE/'MANIFEST.json').read_text())
    if manifest.get('runtime_ready') is not True:raise SystemExit('DRAFT: source/test greens, final pins and separate stage GO required')
    frozen(manifest);input_stats(manifest)
    if not a.unit_acceptance or not a.unit_acceptance_sha or sha(a.unit_acceptance)!=a.unit_acceptance_sha:raise SystemExit('Explicit frozen parent unit acceptance required')
    acceptance=json.loads(Path(a.unit_acceptance).read_text())
    if acceptance.get('accepted_old_unit_contract') is not True or acceptance.get('authorized_stage')!=stage:raise SystemExit('Unit acceptance must cover this explicit CLI stage')
    if acceptance.get('unit_policy')!='44.1-pairwise-used-scalar-v1' or acceptance.get('source45_patch_sha256')!=manifest['source45_patch_sha256']:raise SystemExit('Acceptance covers another pre-count/source')
    if not acceptance.get('evidence_path') or not acceptance.get('evidence_sha256') or not acceptance.get('authorized_by'):raise SystemExit('Parent provenance evidence/authority missing')
    if sha(acceptance['evidence_path'])!=acceptance['evidence_sha256']:raise SystemExit('Unit evidence checksum mismatch')
    prior=None
    if stage!='smoke':
        if not a.prior_receipt or not a.prior_receipt_sha or sha(a.prior_receipt)!=a.prior_receipt_sha:raise SystemExit('Frozen prior stage receipt required')
        prior=json.loads(Path(a.prior_receipt).read_text())
        required='smoke' if stage=='controls' else 'controls'
        if prior.get('stage')!=required or prior.get('completed') is not True or prior.get('frozen_before_after_exact') is not True or prior.get('runtime_manifest_sha256')!=a.manifest_sha:raise SystemExit('Missing exact successful prior stage')
    base=Path({'smoke':'/tmp/trend45_smoke','controls':'/tmp/trend45_controls','run24':'/tmp/trend45_run'}[stage]);base.mkdir(exist_ok=False)
    state={'completed':False,'stage':stage,'runtime_manifest_sha256':a.manifest_sha,'source45_patch_sha256':manifest['source45_patch_sha256']}
    namespace={'__name__':'__runtime_authorized__','manifest':manifest,'acceptance':acceptance,'allow_filters':allow_filters,'unit_acceptance_path':a.unit_acceptance,'unit_acceptance_sha':a.unit_acceptance_sha,'stage':stage,'stage_base':str(base)}
    with (base/'run.log').open('x') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            exec(compile((HERE/'runtime_body.py').read_text(),str(HERE/'runtime_body.py'),'exec'),namespace)
            state['completed']=True
        except BaseException:
            state['traceback']=traceback.format_exc();traceback.print_exc();raise
        finally:
            try:
                frozen(manifest);input_stats(manifest)
                if sha(acceptance['evidence_path'])!=acceptance['evidence_sha256']:raise RuntimeError('Unit evidence changed during execution')
                if sha(a.unit_acceptance)!=a.unit_acceptance_sha:raise RuntimeError('Acceptance changed during execution')
                if prior is not None and sha(a.prior_receipt)!=a.prior_receipt_sha:raise RuntimeError('Prior stage receipt changed')
                state['frozen_before_after_exact']=True
            except BaseException:
                state['frozen_before_after_exact']=False;state['integrity_traceback']=traceback.format_exc();raise
            finally:(base/'terminal_state.json').write_text(json.dumps(state,indent=2)+'\n')
    print('Isolated45 stage complete; STOP before next stage:',str(base/'result.json'))
if __name__=='__main__':main()
