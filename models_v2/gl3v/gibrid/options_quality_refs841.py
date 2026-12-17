"""Opaque old20 reference identity; no forecast/target/source array decoding."""
import json
from .a1_input840 import REPO, ROOT, frozen, digest
from .a1_native840 import expected_keys
from .options_lineage841 import opaque

DOC = ROOT/'prospective_841'
IDENTITY = DOC/'QUALITY_REFERENCE_IDENTITY.json'
OLD_RULES = ('B','XP','T0','C_J','L_J','D','R','F835','V837','N838','A838',
             'K838','V838','I839','K839','S839','C840','H840','S840','K840')


def snapshot():
    from .a1_quality_refs840 import snapshot as prior
    original = prior()
    paths = dict(head=ROOT/'early_840_A1/manifest.json',
        proof=ROOT/'review_840_A1/head_validation.json',
        receipt=ROOT/'deep_840_A1/data/QUALITY_RECEIPT.json',
        exposure=ROOT/'deep_840_A1/data/EXPOSURE.jsonl')
    for path in paths.values(): frozen(path)
    head, proof, receipt = [json.loads(paths[k].read_text()) for k in ('head','proof','receipt')]
    if not (proof['passed'] is True and proof['global_support_passed'] is True and proof['files'] == 54 and
            proof['primary_manifest_sha256'] == digest(paths['head']) and head['passed'] is True):
        raise ValueError('OPTIONS841_OLD840_HEAD_PROOF')
    if receipt['ledger_rows'] != 1080 or receipt['exposure_sha256'] != opaque(paths['exposure']):
        raise ValueError('OPTIONS841_OLD840_RELEASE_IDENTITY')
    exposure = [json.loads(line) for line in paths['exposure'].read_text().splitlines()]
    keys = expected_keys()
    if set(head['arrays']) != keys or [r['key'] for r in exposure] != sorted(keys):
        raise ValueError('OPTIONS841_OLD840_EXACT54')
    records = original['arrays']
    for key in sorted(keys):
        row = head['arrays'][key]; path = ROOT/'early_840_A1'/row['file']
        if row['file'] != key+'.npz' or opaque(path) != row['sha256']:
            raise ValueError('OPTIONS841_OLD840_BODY_CHANGED:'+key)
        records[key]['840'] = dict(path=str(path.relative_to(ROOT)), file=row['file'], sha256=row['sha256'])
    for row in exposure:
        if tuple(row['rules']) != OLD_RULES or set(row['forecasts_sha256']) != set(OLD_RULES) or row['ledger_rows'] != 20:
            raise ValueError('OPTIONS841_OLD20_EXPOSURE_PROTOCOL')
    return dict(scope='OPTIONS841_DEV_QUALITY_REFERENCE_BYTES_ONLY', arrays=records,
        old840_exposure={r['key']:r for r in exposure},
        metadata_sha256=dict(original['metadata_sha256'], **{k:digest(v) for k,v in paths.items()}),
        decoded_arrays=0, source_values_decoded=0, current_Y_reads=0, losses=0, final=0)


if __name__ == '__main__':
    import sys
    from pathlib import Path
    if sys.argv[1:] != ['--seal-metadata']:
        raise SystemExit('metadata only: --seal-metadata')
    frozen(Path(__file__).resolve())
    value = snapshot()
    with IDENTITY.open('x') as out:
        json.dump(value,out,sort_keys=True,indent=2);out.write('\n')
    print('PASS opaque old20 references; decoded arrays/targets/losses0')
