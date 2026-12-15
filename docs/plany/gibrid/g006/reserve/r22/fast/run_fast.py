"""Own exact DAG variant; original short fixtures remain the reference."""
import argparse
from datetime import date
import json
from pathlib import Path
import resource
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import real
import model
from s_synthetic import SyntheticSource
from s_flow import Flow
from s_sink import Sink
from s_digest import verify_code_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tests-only', action='store_true')
    parser.add_argument('--until', default='2015-04-04')
    parser.add_argument('--folder')
    parser.add_argument('--code-lock')
    args = parser.parse_args()
    if args.tests_only:
        suite = unittest.defaultTestLoader.loadTestsFromNames(['test_math', 'test_clock', 'test_s_contour'])
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if args.folder is None or args.code_lock is None:
        parser.error('--folder and --code-lock required for synthetic flow')
    started, cpu = time.monotonic(), time.process_time()
    version = verify_code_lock(args.code_lock)
    flow = Flow(SyntheticSource(), sink=Sink(args.folder, code_version=version))
    original = flow.issue
    def logged(day):
        original(day)
        if day.day == 1 or day.day % 14 == 0:
            print('SYNTHETIC FAST completed', day, 'issued', flow.counts['issued'], flush=True)
    flow.issue = logged
    seal = flow.run(date(2015, 1, 1), date.fromisoformat(args.until))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {'artificial_only': True, 'seconds': time.monotonic()-started,
               'cpu_seconds': time.process_time()-cpu,
               'process_peak_bytes': rss if sys.platform == 'darwin' else rss*1024,
               'output_bytes': sum(x.get('bytes', 0) for x in seal['streams']),
               'seal': seal, 'historical_S_opened': 0, 'E_opened': 0,
               'tracemalloc': False, 'rational_eager_bit_budget': 8192}
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
