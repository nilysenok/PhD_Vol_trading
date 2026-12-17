"""One root-authorized metadata-only 2018 projection; never a model/quality reader."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
EXPECTED = {
    1: 'cb7bafa0bb54a07bb4eeefe708d4847307b0cec92e6c947eb4336491acb7f0c7',
    5: '51885a966784ddca64f35bec6bbae99ce42056ae697621c7603ea81e7bc35cc2',
    22: '41cfdd0b8548cea381d5da05a43b4fa67114a0e0640c1ab5eadbacde82074370',
}
NAMES = ('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR',
         'MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
COLUMNS = ('ticker', 'date', 'tp')


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def project(path):
    # This function is called only after all three opaque identities pass.
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(path).schema_arrow
    if not set(COLUMNS) <= set(schema.names):
        raise ValueError('H152_METADATA_MISSING_KEY_SCHEMA')
    # No numeric-column footer statistics or numeric value pages are requested.
    start, end = datetime(2018, 1, 1), datetime(2019, 1, 1)
    predicate = ((ds.field('date') >= start) & (ds.field('date') < end) &
                 (ds.field('tp') >= start) & (ds.field('tp') < end) &
                 (ds.field('tp') > ds.field('date')))
    table = ds.dataset(path, format='parquet').scanner(
        columns=list(COLUMNS), filter=predicate).to_table()
    if tuple(table.column_names) != COLUMNS:
        raise ValueError('H152_METADATA_COLUMN_SCOPE')
    rows = table.to_pylist()
    keys = []
    for row in rows:
        name, origin, target = (row[c] for c in COLUMNS)
        if name not in NAMES or not (start <= origin < target < end):
            raise ValueError('H152_METADATA_WINDOW_OR_UNIVERSE')
        keys.append((name, origin.isoformat(), target.isoformat()))
    if not keys or len({(n, s) for n, s, _ in keys}) != len(keys):
        raise ValueError('H152_METADATA_EMPTY_OR_DUPLICATE')
    if {n for n, _, _ in keys} != set(NAMES):
        raise ValueError('H152_METADATA_FIXED17')
    keys.sort()
    encoded = ''.join(','.join(row) + '\n' for row in keys).encode()
    return dict(schema={f.name: str(f.type) for f in schema},
                projected_columns=list(COLUMNS), keys=encoded,
                rows=len(keys), counts={n: sum(k[0] == n for k in keys) for n in NAMES},
                key_sha256=sha256(encoded).hexdigest())


def collect(paths, expected, out, *, authorized=False):
    if authorized is not True:
        raise PermissionError('H152_METADATA_ROOT_AUTH_REQUIRED')
    if set(paths) != {1, 5, 22} or set(expected) != set(paths):
        raise ValueError('H152_METADATA_EXACT_THREE')
    out.mkdir(exist_ok=False)
    intent = dict(purpose='H152_2018_KEY_METADATA_ONLY', projected_columns=list(COLUMNS),
                  historical_accepted_signature='CURRENT_BYTES_ONLY',
                  forecast_target_parameter_loss_values_read=0,
                  physical_byte_isolation_claim=False)
    (out/'RUN_INTENT.json').write_text(json.dumps(intent, sort_keys=True, indent=2)+'\n')
    actual = {h: digest(paths[h]) for h in sorted(paths)}
    if actual != expected:
        raise ValueError('H152_METADATA_OPAQUE_SHA_MISMATCH')
    records = {}
    for h in sorted(paths):
        row = project(paths[h])
        keybytes = row.pop('keys')
        filename = f'H152_full_2018_h{h}_keys.csv'
        (out/filename).write_bytes(keybytes)
        records[str(h)] = dict(row, keyfile=filename, path=str(paths[h]), sha256=actual[h])
    result = dict(intent, passed=True, artifacts=records,
                  predicate='2018-01-01 <= date < tp < 2019-01-01',
                  source_rowgroup_numeric_statistics_read=False,
                  quality=False, morning_availability_proven=False)
    (out/'METADATA.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    return result


def main():
    if sys.argv[1:] != ['--metadata-root-authorized']:
        raise SystemExit('CLOSED: use exact --metadata-root-authorized only after root freeze/grant')
    paths = {h: REPO/'data/regen/gl3v_gibrid/krug_152'/f'H152_P22_full_h{h}.parquet'
             for h in EXPECTED}
    collect(paths, EXPECTED, HERE/'h152_dev2018_metadata', authorized=True)
    print('PASS H152 2018 key metadata only; numeric forecast/RV/theta/loss reads0')


if __name__ == '__main__':
    main()
