"""Independent six-packet descriptive audit. Explicit root flag; no model fit."""
import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEEP = ROOT / 'deep_841/diagnostics'
PRIMARY = HERE / 'dev_oracle_budget'
FILES = {
 'full_2016_1.npz':'25cd106b468fca96c454e012dc382e716c8848c5177c179a015d7d3f10ce3685',
 'full_2016_5.npz':'86ccdb8f17bed641a66ad0e2650db6d553effe2672330e217657269f435fd613',
 'full_2016_22.npz':'58db1fc16596f88221a9dfc7f2c522254792ecc3f706b27e7f35ba5503990cf3',
 'T2019_2018_1.npz':'e964e9982be4e6857b2231478ebfe8d95254180ec7bd7209fe8dfcdbec6b756a',
 'T2019_2018_5.npz':'93e51182d2e6e4a8dfd82025077516d1bef9f161b2c5107c2e09e3577a19c32d',
 'T2019_2018_22.npz':'08eee03819dd4f55bceae0c5ff8cefc0d108d632d5c2b6a673fcad881110f760'}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(a, b):
    assert abs(float(a) - float(b)) <= 1e-11, (a, b)


def qlike(r):
    return math.fsum((r - 1, -math.log(r)))


def grouped(r, w, labels):
    rows = {}
    for key in np.unique(labels):
        use = labels == key
        mass = math.fsum(w[use])
        total = math.fsum(float(a) * float(b) for a, b in zip(w[use], r[use]))
        m = total / mass
        b = math.log(m)
        baseline = math.fsum(float(a) * qlike(float(v)) for a, v in zip(w[use], r[use]))
        # Direct optimized action, independently of W*QLIKE(A/W).
        benefit = math.fsum(float(a) * (float(v) * -math.expm1(-b) - b)
                            for a, v in zip(w[use], r[use]))
        rows[str(key)] = dict(cells=int(use.sum()), W=mass, A=total, b=b,
            baseline_loss=baseline, oracle_gain=benefit, oracle_loss=baseline-benefit)
    return rows


def run():
    # All opaque body/primary hashes checked before importing decoder or decoding.
    receipt = DEEP / 'DEEP_RECEIPT.json'
    assert digest(receipt) == 'd40f5228a179e29f9b548f1490a4a9b9cc6c94aef65c613cd525dc29d5a12d91'
    for name, expected in FILES.items():
        assert digest(DEEP / name) == expected
    source = json.loads((PRIMARY / 'RECEIPT.json').read_text())
    for name, expected in source['outputs_sha256'].items():
        assert digest(PRIMARY / name) == expected
    from docs.plany.gibrid.deep_841.output import decode
    with (PRIMARY / 'summary.csv').open() as stream:
        summaries = {(r['key'], r['baseline']): r for r in csv.DictReader(stream)}
    with (PRIMARY / 'groups.csv').open() as stream:
        observed = {(r['key'], r['baseline'], r['partition'], r['group']): r
                    for r in csv.DictReader(stream)}
    assert len(summaries) == 30
    expected_keys, carriers, clock_report = set(), [], []
    for filename in FILES:
        data = decode(DEEP / filename)
        key = filename[:-4]
        tag, year, horizon = key.split('_')
        mask = np.asarray(data['original_mask'])
        weights = np.asarray(data['original_weights'])[mask]
        origin = np.asarray(data['origin'], dtype='datetime64[D]')
        s = np.broadcast_to(origin[:, None], mask.shape)[mask]
        target = np.asarray(data['actual_target_dates'], dtype='datetime64[D]')[mask]
        names = np.broadcast_to(np.asarray(data['names'])[None, :], mask.shape)[mask]
        assert mask.dtype == bool and mask.shape[1] == 17
        assert np.isfinite(weights).all() and (weights > 0).all()
        close(math.fsum(weights), 1)
        assert (target > s).all() and (target <= np.datetime64(year+'-12-31')).all()
        assert (origin.astype('datetime64[Y]').astype(str) == year).all()
        base = np.asarray(data['contrasts']['ALJ']['cells']['rho'])[mask]
        labels = dict(overall=np.full(len(base), 'ALL'), origin=s.astype(str),
                      target_date=target.astype(str), name=names)
        # Establish actual bijection of these partitions, not just equal gains.
        pairs = set(zip(labels['origin'], labels['target_date']))
        bijective = len(pairs) == len(set(labels['origin'])) == len(set(labels['target_date']))
        clock_report.append(dict(key=key, origins=len(set(labels['origin'])),
            target_dates=len(set(labels['target_date'])), pairs=len(pairs),
            partitions_bijective=bijective))
        for rule, contrast in [('LJ', None), ('A841','ALJ'), ('L841','LLJ'), ('S841','SLJ'), ('K841','KLJ')]:
            if contrast is None:
                r = base
            else:
                cell = data['contrasts'][contrast]['cells']
                np.testing.assert_array_equal(np.asarray(cell['rho'])[mask], base)
                r = base * np.exp(-np.asarray(cell['logratio'])[mask])
            assert np.isfinite(r).all() and (r > 0).all()
            row = summaries[(key, rule)]
            baseline = math.fsum(float(a)*qlike(float(v)) for a, v in zip(weights, r))
            close(baseline, row['baseline_loss'])
            for kind, label in labels.items():
                computed = grouped(r, weights, label)
                close(math.fsum(z['oracle_gain'] for z in computed.values()), row[kind+'_oracle_gain'])
                for group, values in computed.items():
                    identity = (key, rule, kind, group)
                    expected_keys.add(identity)
                    for field, value in values.items():
                        close(value, observed[identity][field])
            if bijective:
                close(row['origin_oracle_gain'], row['target_date_oracle_gain'])
        carriers.extend((tag, str(n), str(v), int(horizon)) for n, v in zip(names, target))
    assert set(observed) == expected_keys
    episodes = {}
    for tag, name, day, h in carriers:
        episodes.setdefault((tag, name, day), set()).add(h)
    with (PRIMARY / 'overlap_counts.csv').open() as stream:
        overlaps = list(csv.DictReader(stream))
    for row in overlaps:
        tag = row['branch']
        selected = {k:v for k,v in episodes.items() if k[0] == tag}
        expect = dict(cell_members=sum(c[0] == tag for c in carriers),
            unique_name_target_episodes=len(selected),
            multiple_horizon_episodes=sum(len(v)>1 for v in selected.values()),
            three_horizon_episodes=sum(len(v)==3 for v in selected.values()),
            unique_target_dates=len({k[2] for k in selected}),
            max_horizon_multiplicity=max(map(len, selected.values())))
        for field, value in expect.items():
            assert int(row[field]) == value
    out = HERE / 'REVIEW_BUDGET_ACTUAL_VALIDATION.json'
    assert not out.exists()
    result = dict(passed=True, files=6, summaries=30, groups=len(expected_keys),
        overlaps=overlaps, clocks=clock_report, source_files_sha256=FILES,
        primary_receipt_sha256=digest(PRIMARY/'RECEIPT.json'),
        new_fits=0, new_forecasts=0, final_reads=0,
        interpretation='HINDSIGHT_CAPACITY_NOT_PREDICTABILITY_NONADDITIVE')
    out.write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print('PASS', len(expected_keys), 'groups; exact30 summaries/overlap/actual clocks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual-root-authorized', action='store_true', required=True)
    parser.parse_args()
    run()
