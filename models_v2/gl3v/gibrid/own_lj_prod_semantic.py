"""Isolated metadata fixtures, never a real candidate, source or final learner."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from . import own_lj_prod_gate as gate
from .own_lj_prod_metadata import CONFIGS,metadata_hashes


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')


def read(path):return json.loads(path.read_text())
def checksum(path):return sha256(path.read_bytes()).hexdigest()


def fixture(root):
    doc=root/'metadata';doc.mkdir()
    for name in ('card.md','evidence.md'): (root/name).write_text('PURE SYNTHETIC NOT AN APPROVAL\n')
    adapters=['models_v2.gl3v.gibrid.synthetic_source','models_v2.gl3v.gibrid.synthetic_procedure']
    lock=[]
    for name in adapters:
        p=root/(name.replace('.','/')+'.py');p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text('# Empty fixture; never imported and not a learner.\n')
        lock.append(dict(path=str(p.relative_to(root)),sha256=checksum(p)))
    write(doc/'SOURCE_CODE_LOCK.json',lock);(doc/'PASPORT.md').write_text('Synthetic only.\n')
    rule=checksum(root/'card.md');candidate='PURE_SYNTHETIC_NOT_QUALIFIED'
    contract=dict(scope='PURE_SYNTHETIC_CONTRACT',range=dict(axis='raw_observation_date',start='2014-06-09',end='2025-12-31'))
    q=dict(scope='OWN_LJ_ABSOLUTE_FINAL_PROCEDURE',candidate=candidate,qualified_6_of_6=True,
           production_card='card.md',rule_sha256=rule,decision_artifact='decision.json',
           independent_verdict='qualification_review.json',required_sources=['raw_S01'],
           source_contracts={'raw_S01':contract},source_provider_module=adapters[0],candidate_procedure_module=adapters[1])
    write(root/'decision.json',dict(candidate=candidate,rule_sha256=rule,
          decisions=[dict(branch=b,h=h,passed=True) for b in ('full','T2019') for h in (1,5,22)]))
    write(root/'qualification_review.json',dict(candidate=candidate,rule_sha256=rule,
          early_qualification_passed=True,decision_sha256=checksum(root/'decision.json')))
    write(root/'composition_review.json',dict(candidate=candidate,rule_sha256=rule,
          final_composition_compatible=True,evidence_sha256=checksum(root/'evidence.md')))
    write(root/'admission.json',dict(source='raw_S01',admission_passed=True,
          admission_scope='OWN_LJ_FINAL_SOURCE_ADMISSION',admitted_scope=contract['scope'],
          admitted_range=dict(axis='raw_observation_date',start='2014-01-01',end='2025-12-31')))
    source=dict(scope=q['scope'],raw_S01=dict(final_read_allowed=True,admission_artifact='admission.json',
                admission_sha256=checksum(root/'admission.json'),required_scope=contract['scope'],required_range=contract['range']),
                protected_OOS_read_allowed=False,closed_component_training_allowed=False)
    comp=dict(status='PASS',final_read_allowed=True,independent_verdict='composition_review.json',evidence_document='evidence.md')
    auth=dict(scope=q['scope'],read_allowed=True,OOS_read_allowed=False,closed_component_training_allowed=False,
              required_source_code_review='code_review.json')
    for name,value in [('QUALIFICATION.json',q),('SOURCE_ALLOWLIST.json',source),
                       ('HYBRID_COMPATIBILITY.json',comp),('FINAL_READ_AUTH.json',auth)]:write(doc/name,value)
    write(root/'code_review.json',dict(candidate=candidate,source_code_review_passed=True,
          source_code_lock_sha256=checksum(doc/'SOURCE_CODE_LOCK.json'),metadata_sha256=metadata_hashes(doc)))
    return doc


def modify(path,fn):
    a=read(path);fn(a);write(path,a)


def rebind(root,doc):
    modify(root/'code_review.json',lambda a:a.update(metadata_sha256=metadata_hashes(doc)))


def case(change=None,rebind_config=False,wrong_branch=False,wrong_root=False):
    with TemporaryDirectory(prefix='own_lj_semantic_') as temp:
        root=Path(temp).resolve();doc=fixture(root)
        if change:change(root,doc)
        if rebind_config:rebind(root,doc)
        def git(*args):
            if args==('branch','--show-current'):return b'other' if wrong_branch else b'gl3-v-gibrid'
            if args==('rev-parse','--show-toplevel'):return str(root/'other' if wrong_root else root).encode()
            raise AssertionError('unexpected git request')
        def committed(p):
            p=Path(p);p=p if p.is_absolute() else root/p
            assert p.is_file();return p
        with patch.object(gate,'REPO',root),patch.object(gate,'DOC',doc),patch.object(gate,'git',git), \
             patch.object(gate,'committed',committed),patch.object(gate.importlib,'import_module',side_effect=AssertionError('source import')):
            if change or wrong_branch or wrong_root:
                try:gate.run_registered()
                except ValueError:return
                raise AssertionError('invalid fixture admitted to source import')
            assert gate.preflight()['candidate']=='PURE_SYNTHETIC_NOT_QUALIFIED'


def main():
    original={name:(gate.DOC/name).read_bytes() for name in CONFIGS}
    case()  # Positive metadata fixture, no module import or learner implementation.
    case(wrong_branch=True);case(wrong_root=True)
    case(lambda r,d:modify(d/'HYBRID_COMPATIBILITY.json',lambda a:a.update(status='PENDING')))
    case(lambda r,d:modify(d/'QUALIFICATION.json',lambda a:a.update(candidate=None)))
    case(lambda r,d:modify(d/'QUALIFICATION.json',lambda a:a.update(qualified_6_of_6=False)))
    case(lambda r,d:modify(d/'QUALIFICATION.json',lambda a:a.update(source_provider_module=None)),True)
    case(lambda r,d:modify(d/'QUALIFICATION.json',lambda a:a.update(candidate_procedure_module=None)),True)
    case(lambda r,d:modify(d/'SOURCE_ALLOWLIST.json',lambda a:a['raw_S01'].update(admission_artifact=None)),True)
    case(lambda r,d:modify(r/'composition_review.json',lambda a:a.update(rule_sha256='wrong')))
    case(lambda r,d:(r/'evidence.md').write_text('changed evidence'))
    case(lambda r,d:modify(r/'decision.json',lambda a:a.update(synthetic_changed=True)))
    for config in CONFIGS:
        case(lambda r,d,c=config:modify(d/c,lambda a:a.update(synthetic_changed=True)))
    def source_change(root,doc,fn):
        modify(root/'admission.json',fn)
        modify(doc/'SOURCE_ALLOWLIST.json',lambda a:a['raw_S01'].update(admission_sha256=checksum(root/'admission.json')))
    case(lambda r,d:source_change(r,d,lambda a:a['admitted_range'].update(end='2018-12-31')),True)
    case(lambda r,d:source_change(r,d,lambda a:a.update(admission_scope='DEV_ONLY')),True)
    case(lambda r,d:source_change(r,d,lambda a:a.update(admitted_range=None)),True)
    case(lambda r,d:modify(r/'admission.json',lambda a:a.update(synthetic_changed=True)))
    def missing_request(root,doc):
        modify(doc/'QUALIFICATION.json',lambda a:a['source_contracts']['raw_S01'].update(range=None))
        modify(doc/'SOURCE_ALLOWLIST.json',lambda a:a['raw_S01'].update(required_range=None))
    case(missing_request,True)
    assert original=={name:(gate.DOC/name).read_bytes() for name in CONFIGS}
    print('PASS isolated production metadata gates; no real qualification, source or learner')


if __name__=='__main__':main()
