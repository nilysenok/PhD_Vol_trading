"""Export only completed, hash-bound fixed diagnostics; no source/model readers."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from .analysis_helpers import outer_mechanism, episode_rows
from models_v2.gl3v.gibrid.a1_native840 import NAMES
import numpy as np

HERE = Path(__file__).parent
INPUT = HERE/'diagnostics_recovery1'
OUT = HERE/'compact_report'
RECEIPT_SHA = '81c89c54d2440f9e65b7c8e8431e20db7ca0d0ad06e97683a4268c01eb059301'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_bytes(rows):
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def inputs():
    receipt = INPUT/'DEEP_RECEIPT.json'
    if digest(receipt) != RECEIPT_SHA:
        raise ValueError('COMPLETED_DEEP_RECEIPT_CHANGED')
    data = json.loads(receipt.read_text())
    if data['files'] != 54 or len(data['keys']) != 54 or len(data['outputs_sha256']) != 55:
        raise ValueError('EXACT_COMPLETED54_REQUIRED')
    for name, expected in data['outputs_sha256'].items():
        if digest(INPUT/name) != expected:
            raise ValueError('COMPLETED_DIAGNOSTIC_CHANGED:'+name)
    return data


def run(check=False):
    receipt = inputs()
    summary = json.loads((INPUT/'summary.json').read_text())
    if len(summary['transfer']) != 324 or len(summary['concentration']) != 162:
        raise ValueError('FIXED_COMPACT_TABLE_COUNTS')
    events = episode_rows(summary['target_episodes'])
    mechanisms, source, name_rows = [], {}, []
    for key in receipt['keys']:
        value = json.loads((INPUT/(key+'.json')).read_text())
        branch, block, horizon = key.split('_')
        for contrast, row in value['contrasts'].items():
            gains = np.array(row['cells']['gain']).sum(0)
            for i, name in enumerate(NAMES):
                name_rows.append(dict(branch=branch, block=block, h=int(horizon), contrast=contrast,
                    name=name, gain=float(gains[i]),
                    linear_gain=float(np.array(row['cells']['linear_gain'])[:, i].sum()),
                    convex_cost=float(np.array(row['cells']['convex_cost'])[:, i].sum())))
    for branch, year in (('full', 2016), ('T2019', 2018)):
        for h in (1, 5, 22):
            d = json.loads((INPUT/f'{branch}_{year}_{h}.json').read_text())
            mechanisms.append(outer_mechanism(d, branch, h))
            if h == 1:
                source[branch] = dict(cut=d['source']['cut'],
                    raw_pairs=d['source']['raw_process_pairs'],
                    raw_pair_D=d['source']['raw_process_pair_D'],
                    native_teacher_rows=d['source']['native_teacher_rows'],
                    native_teacher_origin_days=d['source']['native_teacher_origin_days'],
                    count_weighted=d['stationary']['source']['count'],
                    prior_probability=d['stationary']['source']['prior_probability'],
                    stationary_checks=d['stationary']['checks'])
    data = {'transfer.csv': csv_bytes(summary['transfer']),
            'concentration.json': json_bytes(summary['concentration']),
            'name_gain.csv': csv_bytes(name_rows),
            'target_episodes.csv': csv_bytes(events),
            'outer_mechanism.json': json_bytes(dict(moments=mechanisms, source=source))}
    by_branch = {}
    for row in events:
        count = by_branch.setdefault(row['branch'], dict(unique_branch_name_target=0, h1_members=0, h5_members=0, h22_members=0, all3=0))
        count['unique_branch_name_target'] += 1
        count['all3'] += row['horizons'] == '1|5|22'
        for h in (1, 5, 22):
            count[f'h{h}_members'] += row[f'h{h}_members']
    evidence = dict(scope='FIXED_COMPLETED_DEEP_EXPORT_ONLY', deep_receipt_sha256=RECEIPT_SHA,
        same_quality_auth_sha256=receipt['evidence']['same_quality_permit']['quality_auth_sha256'],
        local_large_outputs_sha256=receipt['outputs_sha256'],
        compact_counts=dict(transfer=324, concentration=162, unique_branch_name_target=len(events)),
        events_by_branch=by_branch, cross_h_loss_pooled=False, new_fits=0,
        new_forecasts=0, source_reads=0, current_Y_reads=0,
        exporter_sha256=digest(Path(__file__)), helper_sha256=digest(HERE/'analysis_helpers.py'),
        outputs={name:dict(sha256=sha256(raw).hexdigest(), bytes=len(raw)) for name, raw in data.items()})
    data['COMPACT_INPUTS.json'] = json_bytes(evidence)
    if not check:
        OUT.mkdir(exist_ok=True)
        if any(OUT.iterdir()):
            raise ValueError('PRESERVE_PREVIOUS_COMPACT_EXPORT')
    for name, raw in data.items():
        path = OUT/name
        if check:
            if path.read_bytes() != raw:
                raise ValueError('COMPACT_EXPORT_REPLAY_DIFFERS:'+name)
        else:
            with path.open('xb') as stream:
                stream.write(raw)
    inputs()
    print(json.dumps(dict(passed=True, files={name:len(raw) for name, raw in data.items()}, events=by_branch), sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true'); mode.add_argument('--check', action='store_true')
    args = parser.parse_args(); run(args.check)
