"""Already authorized key-only H1522018 vs signed S01 ordinal check; no Parquet."""
import csv
from datetime import datetime
from hashlib import sha256
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def checked(path, expected):
    value = path.read_bytes()
    if sha256(value).hexdigest() != expected:
        raise ValueError('KEY_BYTES_CHANGED:'+str(path))
    return value


def run():
    source_doc = REPO/'docs/plany/gibrid/source_s01_canonical_keys/KEYS_VERDICT.json'
    source = json.loads(source_doc.read_text())
    if not (source['passed'] is True and source['keys_metadata_admitted'] is True and
            source['source_file_sha256'] == '95321bce688416eea91da83525a3694a168911108e29785bf07f542489abc66e'):
        raise ValueError('SIGNED_S01_KEY_SCOPE')
    names = source['fixed17']
    if len(names) != 17 or len(set(names)) != 17:
        raise ValueError('UNIVERSE')
    prefix = source['prefixes']['T2019']
    raw = checked(REPO/prefix['keyfile'], prefix['keyfile_sha256'])
    axes = {name: [] for name in names}
    source_reader = csv.DictReader(io.StringIO(raw.decode()))
    if source_reader.fieldnames != ['date', 'ticker']:
        raise ValueError('S01_HEADER')
    for key in source_reader:
        date, name = key['date'], key['ticker']
        if name not in axes or not ('2014-01-01' <= date <= '2018-12-31'):
            raise ValueError('S01_KEY_DOMAIN')
        axes[name].append(date)
    for axis in axes.values():
        if axis != sorted(set(axis)):
            raise ValueError('S01_ORDINAL')
    folder = HERE/'h152_dev2018_metadata'
    receipt_path = folder/'METADATA.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt['passed'] is not True or receipt['projected_columns'] != ['ticker','date','tp']:
        raise ValueError('H152_METADATA_SCOPE')
    rows, differences = [], []
    for h in (1, 5, 22):
        record = receipt['artifacts'][str(h)]
        keybytes = checked(folder/record['keyfile'], record['key_sha256'])
        actual = {name: {} for name in names}
        for name, origin, target in csv.reader(io.StringIO(keybytes.decode())):
            s, v = datetime.fromisoformat(origin).date().isoformat(), datetime.fromisoformat(target).date().isoformat()
            if name not in actual or not ('2018-01-01' <= s < v < '2019-01-01') or s in actual[name]:
                raise ValueError('H152_KEY_IDENTITY')
            actual[name][s] = v
        for name in names:
            axis = axes[name]
            expected = {s: axis[j+h] for j, s in enumerate(axis)
                        if '2018-01-01' <= s < '2019-01-01' and j+h < len(axis)
                        and axis[j+h] < '2019-01-01'}
            got = actual[name]
            missing, extra = set(expected)-set(got), set(got)-set(expected)
            wrong = {s for s in set(expected)&set(got) if expected[s] != got[s]}
            for kind, origins in [('MISSING',missing),('EXTRA',extra),('TARGET_DIFFERENT',wrong)]:
                for s in sorted(origins):
                    differences.append(dict(h=h,ticker=name,status=kind,origin=s,
                                            expected=expected.get(s,''),actual=got.get(s,'')))
            rows.append(dict(h=h,ticker=name,expected=len(expected),actual=len(got),
                             missing=len(missing),extra=len(extra),target_different=len(wrong)))
    out = HERE/'h152_key_compatibility'
    out.mkdir(exist_ok=False)
    for name, fields, contents in (
        ('counts.csv',list(rows[0]),rows),
        ('differences.csv',['h','ticker','status','origin','expected','actual'],differences)):
        with (out/name).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(contents)
    result=dict(passed=not differences, pairs=51, differences=len(differences),
                source_verdict_sha256=sha256(source_doc.read_bytes()).hexdigest(),
                metadata_receipt_sha256=sha256(receipt_path.read_bytes()).hexdigest(),
                source_keys_sha256=prefix['keyfile_sha256'],
                numeric_values_read=0,forecast_clock_equality=False,
                historical_signature=receipt['historical_accepted_signature'])
    (out/'RESULT.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps(result,sort_keys=True))


if __name__ == '__main__':
    run()
