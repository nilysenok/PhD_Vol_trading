"""Compare completed saved C107 roles; absent author is DEFERRED, never rerun."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import c104_artifacts as artifacts
from c107_independent_stage import verify, NAMES


def _leaf(out):
    root = Path(out)
    if (root/'selected').is_dir():
        artifacts.verify(root)
        return root/'selected'
    return root


def _payloads(root):
    events = [json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    result = {}
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        manifest = json.loads((root/event['manifest']).read_text())
        result[event['name']] = manifest
    return result


def _table(root, manifest, view, key):
    return artifacts.verify_table(root, manifest['views'][view]['artifacts'][key])


def _candidate(a_root, b_root, a, b):
    x, y = [_table(root, manifest, 'primary', 'model_training').sort_values(['year', 'selected_order'])
            for root, manifest in ((a_root, a), (b_root, b))]
    if x['sample_id'].tolist() != y['sample_id'].tolist() or x['target_ticks'].tolist() != y['target_ticks'].tolist():
        raise ValueError('independent selected training IDs/targets mismatch')
    if not np.array_equal(x[['b'+str(i) for i in range(8)]], y[['b'+str(i) for i in range(8)]]):
        raise ValueError('independent selected bins mismatch')
    x, y = [_table(root, manifest, 'primary', 'model_trees').set_index('year')
            for root, manifest in ((a_root, a), (b_root, b))]
    for year in range(2015, 2022):
        first, second = json.loads(x.loc[year, 'model_json']), json.loads(y.loc[year, 'model_json'])
        if (first is None) != (second is None):
            raise ValueError('independent annual fit/no-fit mismatch')
        if first is not None and (first['f0'] != second['f0'] or first['trees'] != second['trees']):
            raise ValueError('independent immutable integer trees mismatch')
    x, y = [_table(root, manifest, 'primary', 'positions').sort_values(['ticker', 'bar'])
            for root, manifest in ((a_root, a), (b_root, b))]
    if not np.array_equal(x['position'], y['position']):
        raise ValueError('independent actions/positions mismatch')


def compare(independent_out, author_out=None):
    own = _leaf(independent_out)
    if verify(own)['role'] != 'independent':
        raise ValueError('independent output must be independently completed first')
    available = author_out is not None and Path(author_out).exists()
    if available:
        root = Path(author_out)
        available = (root/'completion.json').is_file()
        if (root/'selected').is_dir():
            available = available and (root/'selected/completion.json').is_file()
    if not available:
        return dict(status='DEFERRED', reason='author output unavailable; independent output preserved',
                    independent_out=str(independent_out), historical_reruns=0)
    other = _leaf(author_out)
    verify(other)
    left, right = _payloads(own), _payloads(other)
    maximum = 0.
    for name in left:
        if name in NAMES:
            _candidate(own, other, left[name], right[name])
        for view in left[name]['views']:
            a = _table(own, left[name], view, 'dni').sort_values(['ticker', 'den'])
            b = _table(other, right[name], view, 'dni').sort_values(['ticker', 'den'])
            if not np.array_equal(a[['ticker', 'den']].to_numpy(), b[['ticker', 'den']].to_numpy()):
                raise ValueError('independent financial day keys mismatch')
            delta = abs(a[['net', 'eksp']].to_numpy()-b[['net', 'eksp']].to_numpy())
            maximum = max(maximum, float(delta.max()) if delta.size else 0.)
            if maximum > 1e-12:
                raise ValueError('independent financial book mismatch')
    return dict(status='PASS', independent_out=str(independent_out), author_out=str(author_out),
                exact_models_actions=True, max_abs_money_error=maximum, historical_reruns=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--independent', required=True)
    parser.add_argument('--author')
    args = parser.parse_args()
    print(json.dumps(compare(args.independent, args.author), sort_keys=True))


if __name__ == '__main__':
    main()
