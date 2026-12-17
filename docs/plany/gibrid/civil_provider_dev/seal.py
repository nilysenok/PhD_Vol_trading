"""Metadata/code-only lock builder; does not grant source permissions."""
from hashlib import sha256
import argparse
import json
from pathlib import Path

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[3]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build():
    own = ROOT / 'docs/plany/gibrid/own_lj_dev/SOURCE_CODE_LOCK.json'
    prod = ROOT / 'docs/plany/gibrid/own_lj_production/SOURCE_CODE_LOCK.json'
    engine = ROOT / 'docs/plany/gibrid/source_closed_forward_origin/civil_provider'
    manifest = json.loads((engine / 'ENGINE_MANIFEST.json').read_text())
    dependencies = {str(own.relative_to(ROOT)): digest(own), str(prod.relative_to(ROOT)): digest(prod),
                    str((engine / 'ENGINE_MANIFEST.json').relative_to(ROOT)): digest(engine / 'ENGINE_MANIFEST.json')}
    for item in json.loads(prod.read_text()):
        if digest(ROOT / item['path']) != item['sha256']:
            raise ValueError('sealed production dependency changed: ' + item['path'])
        dependencies[item['path']] = item['sha256']
    for name, info in manifest['files'].items():
        path = engine / name
        if digest(path) != info['sha256']:
            raise ValueError('sealed engine dependency changed: ' + name)
        dependencies[str(path.relative_to(ROOT))] = info['sha256']
    code = sorted([*DOC.glob('*.py'), DOC / 'PLAN.md', DOC / 'PASPORT.md'])
    return dict(scope='CIVIL_OWN_LJ_DEV_PARITY_ONLY', kind='CODE_ONLY_NO_READ_GRANT',
        files={str(p.relative_to(ROOT)): digest(p) for p in code}, sealed_dependencies=dependencies,
        oracle_manifest_validator_only_sha256=digest(ROOT / 'docs/plany/gibrid/own_lj_dev/data/manifest.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = DOC / 'SOURCE_CODE_LOCK.json'
    raw = json.dumps(build(), indent=2, sort_keys=True) + '\n'
    if args.check:
        if path.read_text() != raw:
            raise SystemExit('STOP_CIVIL_DEV_CODE_LOCK_DIFFERS')
        print('PASS civil DEV code/dependency lock; no read grant')
    else:
        if path.exists():
            raise SystemExit('refuse lock overwrite')
        path.write_text(raw)
        print('WROTE code-only lock; READ_AUTH remains false')
