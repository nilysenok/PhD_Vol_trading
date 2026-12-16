"""No collection without a separate root grant after committed independent review."""
from pathlib import Path
from threading import Event
import argparse,json,signal
from .contract import HERE,load_plan,code_digest
from .transport import HTTPTransport
from .storage import Ledger
from .reuse import bootstrap
from .driver import run

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--collect',action='store_true')
    p.add_argument('--network-admission',type=Path)
    p.add_argument('--output',type=Path,default=HERE/'work')
    args=p.parse_args()
    if not args.collect:
        rows=load_plan();print(json.dumps(dict(plan_keys=len(rows),code_digest=code_digest(),
            network_requests=0,source_model_admission=False,predictor_admission=False)));return
    transport=HTTPTransport(args.network_admission)  # denies before output creation or HTTP
    rows=load_plan();ledger=Ledger(args.output);bootstrap(rows,ledger)
    stop=Event()
    def interrupted(signum,frame):stop.set()
    old={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM)}
    try:print(json.dumps(run(rows,ledger,transport,stop=stop)))
    finally:
        for s,handler in old.items():signal.signal(s,handler)

if __name__=='__main__':main()
