"""End-to-end adapter test on generated values, never calls load_history."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent
BASE, FAST = HISTORY.parent, HISTORY.parent/'fast'
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(FAST)); sys.path.insert(0, str(HISTORY)); sys.path.insert(0, str(HERE))
import gzip
import hashlib
import json
from datetime import date, timedelta
import time
import argparse
import pandas as pd
from s_synthetic import SyntheticSource
from adapter import fixture_source
from history_flow_opt import HistoricalFlow
from history_sink import HistoricalSink


def rows(path):
    out = []
    for file in sorted(path.glob('issuance_*.jsonl.gz')):
        with gzip.open(file, 'rt') as stream:
            out.extend(json.loads(line) for line in stream)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-id', default='01', choices=['01', '02'])
    args = parser.parse_args()
    source = SyntheticSource()
    day, data = date(2014, 1, 1), []
    while day < date(2015, 4, 11):
        data.extend((ticker, pd.Timestamp(day), value) for ticker, value in
                    source.receive(day, day+timedelta(days=1)))
        day += timedelta(days=1)
    frame = pd.DataFrame(data, columns=['ticker', 'date', 'rv'])
    cut = pd.Timestamp('2015-04-04')
    changed = frame.copy()
    changed.loc[changed.date >= cut, 'rv'] = changed.loc[changed.date >= cut, 'rv']*1024+1
    cases = [('base', frame), ('cut', frame.loc[frame.date < cut].copy()), ('changed', changed)]
    reference = rows(BASE/'fast/synthetic_S_fast_03')
    results = []
    for name, f in cases:
        start = time.monotonic()
        folder = HERE/('cache_warm_'+name+'_'+args.run_id)
        version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        sink = HistoricalSink(folder, code_version=version, mode='fixture')
        flow = HistoricalFlow(fixture_source(f, '2016-12-31'), 'E2016', sink)
        seal = flow.run(date(2015, 1, 1), date(2015, 4, 4))
        actual = rows(folder)
        if actual != reference:
            raise AssertionError('adapter differs from own sealed procedural fixture: '+name)
        if any(d >= date(2015, 4, 4) for d in flow.source.calls):
            raise AssertionError('future receipt')
        result = dict(case=name, status='PASS_EXACT_ALL_ISSUANCE_FIELDS', rows=len(actual),
                      seconds=time.monotonic()-start, source_calls=len(flow.source.calls),
                      historical_S_opened=0, E_opened=0,
                      seal_sha256=hashlib.sha256((folder/'block_seal.json').read_bytes()).hexdigest())
        results.append(result)
        print(json.dumps(result), flush=True)
    with (HERE/('CACHE_WARM_'+args.run_id+'.json')).open('x') as out:
        json.dump({'status':'PASS_SYNTHETIC_ADAPTER','cases':results,'history_read':False}, out, indent=2)


if __name__ == '__main__':
    main()
