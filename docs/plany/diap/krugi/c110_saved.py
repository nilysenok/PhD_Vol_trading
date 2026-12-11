"""Production fixed8/14 saved-only verifier. Never imports a fit/executor/ETL."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import verify, within, verify_table
from c110_spec import CENTRES, CONTROL_IDS, VIEWS
from c110_saved_money import verify_money
from c110_saved_source import verify_source
from c110_saved_papers import verify_papers
from c110_saved_models import audited_snapshots
from c110_saved_trace import verify_trace
from c110_summary import verify_summary
from c110_facts import teacher_fingerprint


def view_frames(root, view):
    return {key: verify_table(root, table) for key, table in view['artifacts'].items()}


def verify_candidate(tables, metadata, provenance, name):
    if metadata.get('source_digest') != provenance.get('candidate_raw_digest'):
        raise ValueError('Candidate source digest differs from pre-callback provenance')
    raw = verify_source(tables, metadata, name[:2])
    if name.endswith('-3'):
        if 'model_states' not in tables or len(tables['model_states']):
            raise ValueError('Deterministic M3 cannot contain a learned model')
        snapshots = {}
    else:
        calendar = pd.DatetimeIndex(sorted({day for value in raw.values()
            for day in pd.to_datetime(value.vremya).dt.normalize()}))
        saved = tables['rate']
        rates = pd.Series(saved.rate.to_numpy(float), index=pd.DatetimeIndex(saved.date))
        expected_key = teacher_fingerprint(metadata['source_digest'], rates, calendar)
        if metadata.get('teacher_input_digest') != expected_key:
            raise ValueError('Whole teacher rate/calendar/raw cache provenance differs')
        verify_papers(tables, raw)
        snapshots = audited_snapshots(tables, name)
        observed = {int(y) for value in raw.values() for y in pd.DatetimeIndex(value.vremya).year if y >= 2015}
        if not observed.issubset(snapshots):
            raise ValueError('Missing annual current/cold snapshot')
    ids = {str(y): value['model_id'] for y, value in snapshots.items()}
    if metadata.get('model_snapshot_ids') != ids:
        raise ValueError('Saved snapshot inventory differs')
    verify_trace(tables, metadata, raw, snapshots, name)


def verify_selected(out):
    root = Path(out).resolve()
    result = verify(root)
    if result['status'] != 'PASS' or result['failed_attempts'] or result['attempts'] != 8:
        raise ValueError('C110 requires exactly8successful completed callbacks')
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('round') != 'C110':
        raise ValueError('Wrong production round provenance')
    targets = provenance['target_csv']['values']
    log = [json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    successful = [row for row in log if row['status'] == 'SUCCESS']
    names = [row['name'] for row in successful]
    if len(set(names)) != 8 or set(names) != set(CENTRES)|set(CONTROL_IDS):
        raise ValueError('Unknown/missing/duplicated production callback')
    checked, manifests = 0, []
    for row in successful:
        manifest = json.loads(within(root, row['manifest']).read_text())
        manifests.append(manifest)
        name, views = manifest['name'], manifest['views']
        expected = {'primary'} if name in CENTRES else set(VIEWS)
        if set(views) != expected:
            raise ValueError('Wrong production fixed monetary views')
        for view_name, view in views.items():
            tables = view_frames(root, view)
            verify_money(tables, view['metrics'], manifest['strategy'], targets)
            if name in CENTRES:
                verify_candidate(tables, view['metadata'], provenance, name)
            else:
                x = tables['positions'].position.to_numpy(float)
                if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
                    raise ValueError('Legacy control contractual position invalid')
            checked += 1
    if checked != 14:
        raise ValueError('Incomplete14view production audit')
    verify_summary(json.loads((root/'result.json').read_text()), manifests)
    return dict(result, production_views=checked, status='PASS', history_calls=0,
                saved_checks='rawfeatures/modelwitness/recordedledger/books only; no fit or decisions')


def verify_artifacts(out):
    root = Path(out).resolve()
    authorization = json.loads((root/'authorization.json').read_text())
    if authorization.get('parent_go') != 'C110_ROOT_GO':
        raise ValueError('Missing archived root authority')
    proof = (root/'synthetic_proof.json').read_bytes()
    import hashlib
    if hashlib.sha256(proof).hexdigest() != authorization['proof_sha256']:
        raise ValueError('Archived pre-run proof changed')
    start = json.loads((root/'bootstrap_START.json').read_text())
    success = json.loads((root/'bootstrap_SUCCESS.json').read_text())
    if ((root/'bootstrap_ERROR.json').exists() or start != dict(status='START', stage='bounded_inputs',
            proof_sha256=authorization['proof_sha256']) or success != dict(status='SUCCESS', actual_callbacks=8)):
        raise ValueError('Incomplete/failed root bootstrap cannot pass production verify')
    archived = json.loads(proof)
    if archived.get('status') != 'PASS' or archived.get('check', {}).get('returncode') != 0:
        raise ValueError('Archived synthetic check did not pass')
    if archived.get('environment') != authorization.get('environment'):
        raise ValueError('Archived proof/environment authorization mismatch')
    result = verify_selected(root/'selected')
    result['authorization'] = 'archived exact parent-go/proof'
    return result
