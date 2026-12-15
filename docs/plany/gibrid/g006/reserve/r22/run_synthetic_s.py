"""Procedural synthetic S exercise, never a historical entry point."""
import argparse
from datetime import date
import json
import time
import tracemalloc
from s_synthetic import SyntheticSource
from s_flow import Flow
from s_sink import Sink
from s_digest import verify_code_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--until', default='2015-04-04')
    parser.add_argument('--folder', required=True)
    parser.add_argument('--code-lock', required=True)
    args = parser.parse_args()
    started = time.monotonic()
    tracemalloc.start()
    source = SyntheticSource()
    flow = Flow(source, sink=Sink(args.folder, code_version=verify_code_lock(args.code_lock)))
    original = flow.issue
    def logged(day):
        original(day)
        if day.day == 1 or day.day % 14 == 0:
            print('SYNTHETIC completed', day, 'issued', flow.counts['issued'], flush=True)
    flow.issue = logged
    seal = flow.run(date(2015, 1, 1), date.fromisoformat(args.until))
    current, peak = tracemalloc.get_traced_memory()
    summary = {'artificial_only': True, 'seconds': time.monotonic()-started,
               'python_peak_bytes': peak, 'output_bytes': sum(x.get('bytes', 0) for x in seal['streams']),
               'seal': seal, 'historical_S_opened': 0, 'E_opened': 0}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
