"""Original/optimized own S on one fixed generated frame, no S01 access."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
HISTORY, BASE = HERE.parent, HERE.parent.parent
sys.path.insert(0,str(BASE)); sys.path.insert(0,str(BASE/'fast'))
sys.path.insert(0,str(HISTORY)); sys.path.insert(0,str(HERE))
import argparse
from datetime import date
import json
import time
import resource
from profile_synthetic import artificial
from adapter import fixture_source
from history_sink import HistoricalSink


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant',choices=['original','cached'],required=True)
    parser.add_argument('--case',choices=['periodic','entropy'],required=True)
    parser.add_argument('--report',required=True)
    args = parser.parse_args()
    if args.variant == 'original':
        from history_flow import HistoricalFlow
    else:
        from history_flow_opt import HistoricalFlow
    started,cpu = time.monotonic(),time.process_time()
    source = fixture_source(artificial(args.case),'2016-12-31')
    sink = HistoricalSink(mode='fixture')
    flow = HistoricalFlow(source,'E2016',sink)
    seal = flow.run(date(2015,1,1),date(2015,4,4))
    report = dict(variant=args.variant,case=args.case,artificial_only=True,
                  wall_seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu,
                  peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  streams=seal['streams'],counters=seal['counters'],history_opened=False,E_opened=0)
    with Path(args.report).open('x') as out:json.dump(report,out,indent=2)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
