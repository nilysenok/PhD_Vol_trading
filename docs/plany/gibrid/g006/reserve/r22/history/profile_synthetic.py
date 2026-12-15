"""Selected own-function timings on fixed artificial inputs, no history."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE, FAST = HERE.parent, HERE.parent/'fast'
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(FAST)); sys.path.insert(0, str(HERE))
import argparse
from datetime import date, timedelta
import hashlib
import json
import time
import pandas as pd
import history_flow
import s_choices
from history_sink import HistoricalSink
from adapter import fixture_source, NAMES
from s_synthetic import SyntheticSource


def artificial(case):
    day, rows = date(2014, 1, 1), []
    source = SyntheticSource()
    while day < date(2015, 4, 4):
        if case == 'periodic':
            values = source.receive(day, day+timedelta(days=1))
        else:
            values = []
            if day >= date(2014, 11, 1) and day.weekday() < 5:
                for ticker in NAMES:
                    h = hashlib.sha256(('fixed-R22-fixture-1/'+day.isoformat()+'/'+ticker).encode()).digest()
                    bits = int.from_bytes(h[:8], 'little') >> 12
                    values.append((ticker, 1.+bits/2**52))
        rows.extend((n, pd.Timestamp(day), v) for n, v in values)
        day += timedelta(days=1)
    return pd.DataFrame(rows, columns=['ticker', 'date', 'rv'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=['periodic', 'entropy'], required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    stats, restore = {}, []
    def wrap(owner, name, label):
        original = getattr(owner, name)
        def timed(*a, **k):
            t = time.process_time()
            try: return original(*a, **k)
            finally:
                item = stats.setdefault(label, dict(calls=0, cpu_seconds=0.))
                item['calls'] += 1
                item['cpu_seconds'] += time.process_time()-t
        setattr(owner, name, timed)
        restore.append((owner, name, original))
    for name in ['fit_coarse', 'slope', 'certify_equations', 'coarse_mu', 'choices']:
        wrap(history_flow, name, name)
    for name in ['certify', 'market_scores']:
        wrap(s_choices, name, name)
    start = time.process_time()
    report = dict(artificial_only=True, case=args.case, E_opened=0, history_opened=False)
    try:
        source = fixture_source(artificial(args.case), '2016-12-31')
        flow = history_flow.HistoricalFlow(source, 'E2016', HistoricalSink(mode='fixture'))
        seal = flow.run(date(2015, 1, 1), date(2015, 4, 4))
        report.update(status='PASS', issued=seal['counters']['issued'])
    except Exception as error:
        report.update(status='STOP', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report.update(total_cpu_seconds=time.process_time()-start, selected_functions=stats,
                      timing_note='inclusive categories overlap; not additive')
        with Path(args.report).open('x') as out:json.dump(report,out,indent=2)
        for owner, name, original in restore:setattr(owner, name, original)
    print(json.dumps(report,indent=2), flush=True)


if __name__ == '__main__':
    main()
