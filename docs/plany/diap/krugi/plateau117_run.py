"""Only the two prespecified C117:S5-3 neighbours. Never evaluate the centre."""
import json
from pathlib import Path
from c104_artifacts import canonical, file_sha, verify, verify_table, within
from c104_reproduce import archive_sources
from c110_stage import control_descriptors
from c117_provenance import ROOT, BASE, proof_guard, provenance
from c117_reproduce import validate_frames
from c117_stage import guarded, RunStore, MONEY, TRACE
from c117_saved import (source_proof, verify_money, verify_input_proof, verify_rate_view,
                        VIEW, verify_source, R_YEARS)
from plateau117_policy import verify_policy
from plateau117_registry import append_start

NAME = 'C117:S5-3'
PAIR = {NAME+f':q{q}/10':q for q in (-1,1)}
ROLES = ('author','independent')


def bindings():
    return {p.name:file_sha(p) for p in BASE.glob('plateau117_*.py')}


def stage(out,role,full,proof,register,finish):
    if role not in ROLES:
        raise ValueError('role')
    if role=='author':
        from c117_pipeline import central_result, score_result
    else:
        from c117_independent_pipeline import central_result, score_result
    store = RunStore(out,dict(proof,role=role,plateau=bindings()))
    if 'authorization' in proof:
        archive_sources(store,proof,proof['authorization'])
    results = {}
    for key,q in PAIR.items():
        def call():
            return central_result(full,NAME,years=R_YEARS,q=(q,10))
        m = store.evaluate(key,'S5',lambda:guarded(call,NAME,store),
                           scorer=lambda result:score_result(result,'S5'),
                           on_start=lambda entry:register(key,entry))
        results[key] = m['views']['primary']['metrics']
    finish()
    store.finish(results)


def audit(root,role):
    root = Path(root)
    check = verify(root)
    proof = json.loads((root/'provenance.json').read_text())['provenance']
    log = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    actions = source_proof(root,proof,log,False)
    successes = [e for e in log if e['status']=='SUCCESS']
    if (check['attempts']!=2 or [e['name'] for e in successes]!=list(PAIR)
            or proof['role']!=role or proof['plateau']!=bindings()):
        raise ValueError('plateau inventory')
    results = json.loads((root/'result.json').read_text())
    for event in successes:
        name = event['name']
        m = json.loads(within(root,event['manifest']).read_text())
        view = m['views']['primary']
        meta = view['metadata']
        if (m['name']!=name or set(m['views'])!={'primary'} or m['strategy']!='S5'
                or meta['policy_years']!=list(R_YEARS) or results[name]!=view['metrics']
                or meta['source_digest']!=proof['candidate_raw_digest']):
            raise ValueError('plateau identity')
        t = {k:verify_table(root,v) for k,v in view['artifacts'].items()}
        if not (MONEY|TRACE)<=set(t):
            raise ValueError('incomplete evidence')
        verify_money(t,view['metrics'],'S5',proof['target_csv']['values'])
        verify_input_proof(t['positions'],meta['input_arrays'],rates=t['rate'],calendar=t['source_calendar'])
        if actions is not None:
            verify_rate_view(root,view,VIEW,proof,actions)
        raw = verify_source(dict(t,events=t['sources']),meta,'S5')
        verify_policy(t,meta,raw,NAME,PAIR[name])
    return check


def run(role,go):
    if role not in ROLES or go!='ROOT_GO_C117_PAIR':
        raise PermissionError('pair authority required')
    approval = proof_guard(BASE.parent/'state/c117_pipeline_parent01/proof.json')
    approved = json.loads((BASE.parent/'state/plateau117_freeze.json').read_text())
    if approved!=bindings():
        raise PermissionError('unverified pair code')
    from c105_inputs import load_markets
    full,std,original,sources = load_markets()
    validate_frames((full,std,original))
    def snapshot():
        return provenance(full,std,original,sources,control_descriptors())
    p = snapshot()
    before = canonical(p)
    p['authorization'] = dict(approval,parent_go=go)
    def finish():
        if before!=canonical(snapshot()) or approved!=bindings():
            raise ValueError('input or source drift')
    target = ROOT/f'docs/plany/diap/cel/prosmotry_c117_pair_{role}_S5.csv'
    def register(key,entry):
        append_start(target,key,entry)
    stage(ROOT/f'data/run/diap_c117_pair_{role}_01',role,full,p,register,finish)
