"""Bounded DEV2018 archive identity audit; default closed; no metric functions."""
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from . import h152_metadata2018 as meta

HERE, REPO = meta.HERE, meta.REPO
DOCS = REPO/'docs/plany/gibrid'
LINEAGE = DOCS/'prospective_841/NATIVE_LINEAGE_IDENTITY.json'
LINEAGE_SHA = 'e955d5273c6883a879b110570f361b0e072843164965578e8fd2fdd66b305938'
METADATA = HERE/'h152_dev2018_metadata/METADATA.json'
METADATA_SHA = 'dc9661063d210e8356c83050ac6396815e78a3d17cea9a4f05c6a0ede50e306e'
NATIVE = {
    1: 'd679d6df291b91ed244d29ce9045c18dbad360f079b063576779e19035f4da17',
    5: '9c71a4c90fdc7cde934d905cae15c3e7affd077163597c94bb981f1c2a3f7320',
    22: 'f8be7e0cc8fe862f7b765d219d320d210ad3cf920ce3a2bdafbe66cee9136893',
}
COLUMNS = ['ticker','date','tp','H152_P22','rv']
FIELDS = ('names','s','Y','v','h','tag','block','end')


def require(ok, message):
    if not ok: raise ValueError('H152_VALUES2018:'+message)


def checked(path, expected):
    require(meta.digest(path) == expected, 'SHA:'+str(path))


def project(path):
    import pyarrow.dataset as ds
    start, end = datetime(2018,1,1), datetime(2019,1,1)
    predicate = ((ds.field('date') >= start) & (ds.field('date') < end) &
                 (ds.field('tp') >= start) & (ds.field('tp') < end) &
                 (ds.field('tp') > ds.field('date')))
    table = ds.dataset(path,format='parquet').scanner(columns=COLUMNS,filter=predicate).to_table()
    require(table.column_names == COLUMNS, 'COLUMN_SCOPE')
    return table


def validate(table, native, expected_key_sha, h):
    import numpy as np
    require(tuple(native['names']) == meta.NAMES and int(native['h']) == h and
            str(native['tag']) == 'T2019' and str(native['block']) == '2018', 'NATIVE_SCOPE')
    s, v, y = native['s'], native['v'], native['Y']
    require(y.shape == v.shape == (len(s),17) and len(set(s)) == len(s), 'NATIVE_SHAPE')
    require(((s >= np.datetime64('2018-01-01')) & (s < np.datetime64('2019-01-01'))).all(), 'NATIVE_YEAR')
    require(native['end'] == np.datetime64('2018-12-31'), 'NATIVE_END')
    mask = np.isfinite(y) & (y > 0) & (s[:,None] < v) & (v <= native['end'])
    expected = {(meta.NAMES[i],str(s[d])):(str(v[d,i]),float(y[d,i])) for d,i in zip(*np.where(mask))}
    found = {}
    rows = sorted(table.to_pylist(), key=lambda r:(r['ticker'],r['date'],r['tp']))
    for r in rows:
        name, origin, target = r['ticker'],r['date'],r['tp']
        require(name in meta.NAMES and datetime(2018,1,1) <= origin < target < datetime(2019,1,1), 'WINDOW')
        key = (name,origin.date().isoformat())
        require(key not in found and key in expected, 'MISSING_DUPLICATE_OR_EXTRA')
        require(expected[key][0] == target.date().isoformat(), 'TARGET_IDENTITY')
        require(np.isfinite(r['rv']) and r['rv'] > 0 and np.isfinite(r['H152_P22']) and r['H152_P22'] > 0, 'POSITIVE_FINITE')
        require(float(r['rv']) == expected[key][1], 'EXACT_RV_Y_UNITS_IDENTITY')
        found[key] = r
    require(set(found) == set(expected), 'NATIVE_GRID_NOT_IDENTICAL')
    keybytes = ''.join(f"{r['ticker']},{r['date'].isoformat()},{r['tp'].isoformat()}\n" for r in rows).encode()
    from hashlib import sha256
    require(sha256(keybytes).hexdigest() == expected_key_sha, 'METADATA_KEYS_CHANGED')
    return rows, dict(rows=len(rows),target_identity=True,rv_Y_exact_identity=True,
        no_rescaling=True,key_sha256=expected_key_sha,
        counts={n:sum(r['ticker']==n for r in rows) for n in meta.NAMES})


def run(authorized=False):
    if authorized is not True: raise PermissionError('H152_VALUE_ROOT_AUTH_REQUIRED')
    out = HERE/'h152_dev2018_values'
    out.mkdir(exist_ok=False)
    intent = dict(scope='H152_DEV2018_VALUES_IDENTITY_ONLY',columns=COLUMNS,
        historical_accepted_signature='CURRENT_BYTES_ONLY',metrics=False,
        physical_byte_isolation_claim=False,forecast_issue_clock_equality=False)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent,sort_keys=True,indent=2)+'\n')
    checked(LINEAGE,LINEAGE_SHA);checked(METADATA,METADATA_SHA)
    lineage=json.loads(LINEAGE.read_text());metadata=json.loads(METADATA.read_text())
    paths, natives = {}, {}
    for h in (1,5,22):
        paths[h]=REPO/'data/regen/gl3v_gibrid/krug_152'/f'H152_P22_full_h{h}.parquet'
        row=lineage['records'][f'T2019_2018_{h}']['civil_native']
        require(row['path']==f'civil_provider_dev/data/T2019_2018_{h}.npz' and row['sha256']==NATIVE[h], 'LINEAGE_RECORD')
        natives[h]=DOCS/row['path']
        checked(paths[h],meta.EXPECTED[h]);checked(natives[h],NATIVE[h])
    import numpy as np
    outputs, reports = {}, {}
    for h in (1,5,22):
        with np.load(natives[h],allow_pickle=False) as archive:
            native={k:archive[k].copy() for k in FIELDS}
        outputs[h],reports[str(h)]=validate(project(paths[h]),native,metadata['artifacts'][str(h)]['key_sha256'],h)
    # All three source/target/unit joins pass before any numeric output is saved.
    for h, rows in outputs.items():
        with (out/f'H152_full_2018_h{h}.csv').open('x') as stream:
            writer=csv.DictWriter(stream,fieldnames=COLUMNS);writer.writeheader();writer.writerows(rows)
    result=dict(intent,passed=True,records=reports,lineage_sha256=LINEAGE_SHA,
        metadata_sha256=METADATA_SHA,native_source_sha256=NATIVE,
        h152_source_sha256=meta.EXPECTED,unit='same raw daily return-squared RV as released nativeY')
    (out/'IDENTITY.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print('PASS bounded DEV2018 source/target/unit identity; no metrics')


if __name__ == '__main__':
    if sys.argv[1:] != ['--values-root-authorized']:
        raise SystemExit('CLOSED: exact --values-root-authorized only after root commit/review/grant')
    run(True)
