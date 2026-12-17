"""Build code/metadata-only seal; never opens source/oracle numerical payloads."""
from pathlib import Path
from hashlib import sha256
import json,argparse
from .guard import DOC,ROOT,SCOPE,expected_keys

def digest(p):return sha256(p.read_bytes()).hexdigest()
def build():
    runtime=DOC.parent/'civil_provider_production_runtime/PREPARATION.json'
    prep=json.loads(runtime.read_text())
    if prep['passed'] is not True or prep['pure_only'] is not True:raise ValueError('runtime prep required')
    dependencies=dict(prep['code_sha256'])
    for rel,expected in dependencies.items():
        if digest(ROOT/rel)!=expected:raise ValueError('sealed runtime dependency changed: '+rel)
    dependencies[str(runtime.relative_to(ROOT))]=digest(runtime)
    oldlock=DOC.parent/'own_lj_dev/SOURCE_CODE_LOCK.json'
    for row in json.loads(oldlock.read_text()):dependencies[row['path']]=row['sha256']
    dependencies[str(oldlock.relative_to(ROOT))]=digest(oldlock)
    metadata=ROOT/'docs/plany/gibrid/g006/parts/a558/sources.csv'
    universe=json.loads((DOC/'UNIVERSE.json').read_text())
    if digest(metadata)!=universe['source_metadata_sha256']:raise ValueError('registered source metadata changed')
    dependencies[str(metadata.relative_to(ROOT))]=digest(metadata)
    oracle=DOC.parent/'civil_provider_dev/data/manifest.json';old=json.loads(oracle.read_text())
    refs={r['key']:r['sha256'] for r in old['records']}
    if set(refs)!=expected_keys() or len(old['records'])!=54:raise ValueError('committed oldDEV54 oracle required')
    coverage=json.loads((DOC/'SOURCE_COVERAGE.json').read_text())
    proof_path=ROOT/coverage['independent_verdict'];signature_path=ROOT/coverage['independent_key_signature']
    shared=json.loads(proof_path.read_text());identity_path=DOC.parent/'source_s01_canonical_keys/BYTE_IDENTITY.json'
    for p in (proof_path,signature_path,identity_path):dependencies[str(p.relative_to(ROOT))]=digest(p)
    identity=json.loads(identity_path.read_text())
    for rel,expected in identity['sealed_code_chain_sha256'].items():
        if digest(ROOT/rel)!=expected:raise ValueError('qualified source code chain changed')
        dependencies[rel]=expected
    for prefix in shared['prefixes'].values():dependencies[prefix['keyfile']]=prefix['keyfile_sha256']
    own=sorted(list(DOC.glob('*.py'))+[DOC/'PLAN.md',DOC/'UNIVERSE.json'])
    return dict(scope=SCOPE,kind='CODE_METADATA_ONLY_NO_READ_GRANT',availability_policy='DATED_DAILYBAR_REPLAY_V1',
        files={str(p.relative_to(ROOT)):digest(p) for p in own},sealed_dependencies=dependencies,
        source_helper='models_v2.gl3v.gibrid.screen591.source',allowed_endpoints=['2016-12-31','2018-12-31'],
        oracle_manifest_validator_only=str(oracle.relative_to(ROOT)),oracle_manifest_validator_only_sha256=digest(oracle),
        oracle_records_validator_only=refs)

def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
    payload=json.dumps(build(),sort_keys=True,indent=2)+'\n';target=DOC/'SOURCE_CODE_LOCK.json'
    if a.check:
        if target.read_text()!=payload:raise ValueError('code seal differs')
        print('PASS: newDEV code/metadata seal, no source/oracle payload read')
    else:
        with target.open('x') as out:out.write(payload)
        print('WROTE metadata/code lock; READ_AUTH remains false')
if __name__=='__main__':main()
