"""Frozen S5/1734 metadata contract. No market, git mutation or permission issue."""
import hashlib
import json
from pathlib import Path

REV = '675b014c58c5843ed1e50a19c22d2a11abac2409'
ENGINE_SHA = '808f99d77bea47deba25822e6a79ab3546e15157ddb0af54994767e1767090a8'
ENGINE_CLOSURE_SHA = 'd5eafd2bcf7ac9cb94a319ef27eddcce0c550e52ac5c8e21683491cd27afbb88'
BASE_HASH = 'd25323b9e92b479c'
EXPECTED = ('ff07dcd02837ccd6','44c68b1cd294ce1b','bf6a370fc4148f60',
    '96cd072f05ac47e7','370ad0a7c06e602f','3a8d2292b908921e','019f4710954f3ed8',
    'b3e8c22152859807','470225d5b7d4e1cf','28dd1aa3203c93bf','d03c78a0cfd2bd65',
    'd0e4779fe015582c','44ea1d53e3400807','4ca6ea3cde8f343e','1e4ff7aed8047085',
    'b4d82ef6f66264ed','887cc9b48d1f9e96','3552f2fae89c2421','638374f5b8bf6d7b',
    '8fb1f2c09746187f','2301503365a84cef')
PREP03_MANIFEST_SHA = 'a30301ddcaac1156abefa8db1552637435aee67e7f465cd37fd3aca5cc218ccc'
PREP03_WRAPPERS = {
    's5_1734_frozen_contract.py':'0414848374ab142603f0d19f270ed8938d67923fd0193ed8e585848e9647060a',
    's5_1734_frozen_prepare.py':'89cb70eada456b10d579bcda80e814d25c79c92bc1044093432c9018da4db701',
    's5_1734_frozen_worker.py':'ce4baca79b887b5438184f1b7ecfab931fa1ee4436eadfa88c191d25010a526f'}


def encoded(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def routing_plan(canonical_root,runtime_root):
    """Proposal only. No path links, git repository or callback is installed."""
    return dict(status='UNAPPROVED',canonical_root=str(canonical_root),runtime_root=str(runtime_root),
        root_rule='D.ROOT/RE.ROOT naturally derive from frozen __file__; never assigned',
        isolation='fresh python -I; frozen scripts path only for c_*/luchshij_c*; verify actual __file__ SHA',
        conflict='CEL symlink resolves outside frozen ROOT; native _kommit_git relative_to(ROOT) refuses',
        candidate='explicit real canonical commit callback through existing kommit(files,message) API',
        input_factory_status='UNAPPROVED: native zagruzit hashes whole parquet, including forbidden future bytes',
        input_factory_proposal='native bounded readers + native sobrat_rynok; selected-only hashes; native vorota forV',
        callback_api='kommit(files:list[Path], message:str)->tuple[bool,str]',
        future_orchestrator='separately audited wrapper after unmodified U._proverit; U.ustoj hardcodes15 and zagruzit',
        callback_allowlist=[str(canonical_root/'docs/plany/diap/cel/vorota_zamok.csv')],
        callback_semantics=[
            'No callback implemented or invoked by this preparation.',
            'After separate approval use explicit symlink routing, never ROOT/global mutation.',
            'RO data links must resolve to canonical originals; native _nastoyashchie stays true.',
            'Do not hash complete source parquet; bounded rows and selected provenance only.',
            'Runtime CEL must resolve to canonical CEL; native F_ZAMOK identity remains exact.',
            'Invoke original guard unmodified and naturally match full808f engineSHA.',
            'Fail-closed validator additionally binds all21, including six beyond native15.',
            'Stage only canonical lock file; commit21 exact planned hashes before any V read.',
            'Verify canonical git toplevel,branch,worktree identity,exact lock diff and committed bytes.',
            'No --no-verify bypass; commit failure returnsFalse with evidence, never simulatedTrue.',
            'Interrupted/failed commit leaves locks/evidence intact; no implicit retry or removal.',
            'Result publication/commit is a separate approved allowlist; not authorized here.'],
        required_before_v=['independent routing audit','R proof+independent verdict',
            'parent signature of exact manifest and21descriptors',
            'canonical permission and21lock commit verified after commit',
            'native guard PASS without module/global patch'],
        rejected=['CEL symlink alone','ROOT assignment','modulecache reuse','guard/SHA monkeypatch',
            'isolated git mirror treated as canonical commit','fake signature','fake successful commit'],
        negative_cases=['changed blob/extra c_ file','foreign imported c_* module',
            'changed base/size/K/one neighbour','missing or forged approval',
            'changed proof/verdict/goal/inputSHA','wrong canonical branch/root/path',
            'lock outside allowlist or missing one of21','oldguard refuses',
            'commit failed/interrupted/uncommitted bytes','readV before21commit'])


def future_r_trace():
    return dict(status='NOT_RUN',contract='frozen legacy RAW; no C103 normalization/real2015 transfer',
        baseline_and_neighbours='base+all21 fixed; do not remove/choose by R',
        direct_IRAO=['last observed2014bar and first observed2015bar timestamps/prices',
            'aggregate and all20 child positions on both boundary bars',
            'component series crossing unit gap; actual contribution under same native R book'],
        indirect_IRAO=['10 components use ostalnye16; retain exact affected member IDs',
            'IRAO enters synthetic indices/signals of other16names even without IRAO carry',
            'trace original index/levels/events around gap from same authorized R run'],
        interpretation='R equality proves raw-contract regression only, not economic validity',
        stop_rule='If raw gap affects baseline, disclose economic limitation beforeV; never normalize silently')


def validate_authorization(manifest):
    """Preparation never grants execution; all future external evidence required."""
    required = ('routing_approval','r_proof_sha256','independent_verdict_sha256',
        'parent_signature','canonical_permission_commit','canonical_21_lock_commit')
    absent = [key for key in required if not manifest.get(key)]
    if manifest.get('routing',{}).get('status')!='APPROVED':
        absent.append('approved routing')
    if absent:
        raise PermissionError('DENIED: '+', '.join(absent))
    raise PermissionError('DENIED: preparation has no executor/signature verifier; separate audited leaf required')
