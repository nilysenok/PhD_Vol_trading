"""Semantic final preflight. Metadata only; no source/model import permitted here."""
from pathlib import Path
from hashlib import sha256
import importlib
import json
import subprocess
from .own_lj_prod_metadata import metadata_hashes,source_admission

REPO=Path(__file__).resolve().parents[3]
DOC=REPO/'docs/plany/gibrid/own_lj_production'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO)


def worktree():
    if git('branch','--show-current').decode().strip()!='gl3-v-gibrid':
        raise ValueError('production worktree branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=REPO:
        raise ValueError('production worktree root')


def load(name):return json.loads((DOC/name).read_text())


def committed(path):
    p=Path(path);p=p if p.is_absolute() else REPO/p
    raw=subprocess.check_output(['git','show','HEAD:'+str(p.relative_to(REPO))],cwd=REPO)
    if raw!=p.read_bytes():raise ValueError('unsealed '+str(p))
    return p


def preflight():
    worktree()
    auth=load('FINAL_READ_AUTH.json');q=load('QUALIFICATION.json')
    compatibility=load('HYBRID_COMPATIBILITY.json')
    if compatibility['status']!='PASS' or not compatibility['final_read_allowed']:
        raise ValueError('forecast composition compatibility with G006/G001-G005 unresolved')
    if not q['candidate'] or q['qualified_6_of_6'] is not True:
        raise ValueError('no qualified single candidate with six early gates')
    if auth['scope']!='OWN_LJ_ABSOLUTE_FINAL_PROCEDURE' or q['scope']!=auth['scope']:
        raise ValueError('procedure scope')
    if not auth['read_allowed']:raise ValueError('actual final raw read remains locked')
    if auth['OOS_read_allowed'] or auth['closed_component_training_allowed']:
        raise ValueError('forbidden scope')
    for name in ('FINAL_READ_AUTH.json','QUALIFICATION.json','SOURCE_ALLOWLIST.json',
                 'HYBRID_COMPATIBILITY.json','PASPORT.md','SOURCE_CODE_LOCK.json'):
        committed(DOC/name)
    lock_digest=sha256((DOC/'SOURCE_CODE_LOCK.json').read_bytes()).hexdigest()
    for row in load('SOURCE_CODE_LOCK.json'):

        path=committed(row['path'])
        if sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('code changed')
    card=committed(q['production_card'])
    if sha256(card.read_bytes()).hexdigest()!=q['rule_sha256']:raise ValueError('rule binding')
    comp=json.loads(committed(compatibility['independent_verdict']).read_text())
    evidence=committed(compatibility['evidence_document'])
    if comp.get('candidate')!=q['candidate'] or comp.get('rule_sha256')!=q['rule_sha256'] or comp.get('final_composition_compatible') is not True:
        raise ValueError('independent composition compatibility')
    if comp.get('evidence_sha256')!=sha256(evidence.read_bytes()).hexdigest():
        raise ValueError('composition evidence changed')
    code_review=json.loads(committed(auth['required_source_code_review']).read_text())
    if code_review.get('source_code_lock_sha256')!=lock_digest or code_review.get('candidate')!=q['candidate'] or code_review.get('source_code_review_passed') is not True:
        raise ValueError('production code review binding')
    if code_review.get('metadata_sha256')!=metadata_hashes(DOC):
        raise ValueError('production metadata review binding')
    decision_path=committed(q['decision_artifact'])
    decision=json.loads(decision_path.read_text())
    if decision.get('candidate')!=q['candidate'] or decision.get('rule_sha256')!=q['rule_sha256']:
        raise ValueError('early decision rule binding')
    rows=decision['decisions']
    expected={(b,h) for b in ('full','T2019') for h in (1,5,22)}
    if {(r['branch'],r['h']) for r in rows}!=expected or len(rows)!=6 or not all(r['passed'] is True for r in rows):
        raise ValueError('six distinct native early gates required')
    review=json.loads(committed(q['independent_verdict']).read_text())
    if review['candidate']!=q['candidate'] or review['early_qualification_passed'] is not True or review.get('rule_sha256')!=q['rule_sha256']:
        raise ValueError('candidate independent qualification')
    if review.get('decision_sha256')!=sha256(decision_path.read_bytes()).hexdigest():
        raise ValueError('early decision changed after review')
    source=load('SOURCE_ALLOWLIST.json')
    if source['scope']!='OWN_LJ_ABSOLUTE_FINAL_PROCEDURE' or 'raw_S01' not in q['required_sources']:
        raise ValueError('raw source scope')
    if source['protected_OOS_read_allowed'] or source['closed_component_training_allowed']:
        raise ValueError('source scope')
    for name in q['required_sources']:
        item=source[name]
        if not item['final_read_allowed'] or not item['admission_artifact']:raise ValueError('source admission '+name)
        admission_path=committed(item['admission_artifact'])
        if item.get('admission_sha256')!=sha256(admission_path.read_bytes()).hexdigest():
            raise ValueError('source admission changed after review')
        admission=json.loads(admission_path.read_text())
        source_admission(name,item,q.get('source_contracts',{}).get(name),admission)
        if name=='weekly_NFCI_ANFCI' and not (item['coverage_2020_2025_admitted'] and
                                             item['future_elapsed_contract_admitted']):
            raise ValueError('weekly future coverage/elapsed contract')
    # These are mandatory real adapters, not an identity/fake final learner.
    if not q['source_provider_module'] or not q['candidate_procedure_module']:
        raise ValueError('production adapters missing')
    locked={row['path'] for row in load('SOURCE_CODE_LOCK.json')}
    for name in (q['source_provider_module'],q['candidate_procedure_module']):
        if not name.startswith('models_v2.gl3v.gibrid.') or name.replace('.','/')+'.py' not in locked:
            raise ValueError('unlocked production adapter')
    return q


def run_registered():
    spec=preflight()  # All semantic checks precede these dynamic imports.
    provider=importlib.import_module(spec['source_provider_module'])
    procedure=importlib.import_module(spec['candidate_procedure_module'])
    return procedure.run_from_lj_backbone(provider,spec)
