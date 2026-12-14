"""C113 one-shot structural upper bound. Only verified C112 data projections."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from c104_artifacts import durable_json, file_sha, within
from c113_metadata import COLUMNS, START, metadata
from c113_independent_metadata import metadata as independent

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).resolve().parent
CARD = '761f8d6c788ed6a3d2e0a4fc652e500aa7c432a6cc6e997a8d629246fe76bf5d'


def approved(proof_sha, evidence_sha):
    proof = BASE.parent/'state/c113_metadata_root01'
    if file_sha(proof/'before.sha256') != proof_sha:
        raise PermissionError('Missing signed source list')
    if file_sha(proof/'after.sha256') != proof_sha or ' passed' not in (proof/'CHECK.log').read_text():
        raise PermissionError('Incomplete qualification')
    paths = {}
    for line in (proof/'before.sha256').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        if file_sha(within(ROOT, relative)) != digest:
            raise PermissionError('Changed qualification files')
        paths[relative] = digest
    needed = [*BASE.glob('c113*.py'), *ROOT.glob('tests/diap/test_c113*.py')]
    if not all(str(p.relative_to(ROOT)) in paths for p in needed):
        raise PermissionError('Incomplete C113 source coverage')
    if paths.get('docs/plany/diap/kartochki/C113.md') != CARD:
        raise PermissionError('Card mismatch')
    source = BASE/'c112_evidence.json'
    if file_sha(source) != evidence_sha:
        raise PermissionError('Unbound C112 saved audit')
    evidence = json.loads(source.read_text())
    audit = evidence['audit']
    if (audit['status'], audit['money_views'], audit['position_arrays']) != ('PASS',14,238):
        raise PermissionError('C112 comparison not complete')
    return evidence['sha256']


def project(root, artifact, keys, cutoff):
    path = within(root, artifact['path'])
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
        if digest.hexdigest() != artifact['sha256']:
            raise ValueError('Altered C112 table')
        stream.seek(0)
        return pd.read_parquet(stream, engine='pyarrow', columns=keys,
            filters=[(keys[1], '>=', START), (keys[1], '<', cutoff)])


def bound(path, hashes):
    if file_sha(path) != hashes[str(path.relative_to(ROOT))]:
        raise ValueError('Changed C112 archive metadata')
    return path.read_text()


def read(role, strategy, cutoff, hashes):
    root = ROOT/'data/run'/('diap_c112_'+role+'_01')/'selected'
    events = [json.loads(s) for s in bound(root/'lifecycle.jsonl', hashes).splitlines()]
    name = 'C112:'+strategy+'-1'
    event, = [e for e in events if e['status']=='SUCCESS' and e['name']==name]
    manifest = json.loads(bound(within(root,event['manifest']),hashes))
    if manifest['name'] != name or manifest['attempt_id'] != event['attempt_id']:
        raise ValueError('C112 identity mismatch')
    artifacts = manifest['views']['primary']['artifacts']
    tables = [project(root, artifacts[k], columns, cutoff) for k,columns in COLUMNS.items()]
    result = (metadata if role == 'author' else independent)(*tables, strategy, cutoff)
    return dict(bound={k:artifacts[k]['sha256'] for k in COLUMNS}, support=result)


def execute(out, proof_sha, evidence_sha, parent_go):
    if parent_go != 'ROOT_GO_C113_METADATA_'+proof_sha:
        raise PermissionError('Separate support approval required')
    hashes = approved(proof_sha, evidence_sha)
    out = Path(out)
    out.mkdir(exist_ok=False)
    log = out/'lifecycle.jsonl'
    durable_json(out/'authority.json', dict(proof=proof_sha,evidence=evidence_sha,go=parent_go))
    summary = {}
    for strategy in ('S5','S6'):
        for month in (1,7):
            cutoff = pd.Timestamp(year=2015,month=month,day=1)
            saved = []
            for role in ('independent','author'):
                key = f'{strategy}_{month}_{role}'
                durable_json(log,dict(name=key,status='START'),append=True)
                try:
                    record = read(role,strategy,cutoff,hashes)
                    path = out/(key+'.json')
                    durable_json(path,record)
                    saved.append(json.loads(path.read_text())['support'])
                    durable_json(log,dict(name=key,status='SUCCESS',sha256=file_sha(path)),append=True)
                except BaseException as exc:
                    durable_json(log,dict(name=key,status='ERROR',error=str(exc)),append=True)
                    raise
            if saved[0] != saved[1]:
                raise ValueError('Independent physical support disagreement')
            x = saved[0]
            summary[f'{strategy}_{month}'] = {k:x[k] for k in ('N','counts','status')}
            if x['status'] != 'COLD':
                break
    approved(proof_sha, evidence_sha)
    durable_json(out/'result.json',dict(upper_bounds=summary,ledger=file_sha(log),fit=0,teacher=0))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out','proof-sha','evidence-sha','parent-go'):
        parser.add_argument('--'+key,required=True)
    print(json.dumps(execute(**vars(parser.parse_args())),sort_keys=True))
