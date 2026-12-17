"""V2 is engineering-only until a new explicit root grant is committed/verified."""
from pathlib import Path
from threading import Event
import argparse,json,signal
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.driver import run
from .contract import code_digest
from .snapshot import HERE,load_plan
from .transport import HTTPTransport
from .seed import seed
from .ledger import RecoveryLedger

def main():
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true')
    p.add_argument('--seed-only',action='store_true');p.add_argument('--network-admission',type=Path)
    p.add_argument('--output',type=Path,default=HERE/'work_v2');a=p.parse_args()
    C.require(not(a.collect and a.seed_only),'choose one operation')
    if a.collect:transport=HTTPTransport(a.network_admission)  # deny before any HTTP/output
    plan=load_plan()
    if not(a.collect or a.seed_only):
        print(json.dumps(dict(code_digest=code_digest(),seed=371,retry=1,fresh=1932,new_attempts=1933,network_requests=0)));return
    seed(a.output,plan);ledger=RecoveryLedger(a.output,plan)
    if a.seed_only:print('371 byte-exact accepted seeds prepared; HTTP0');return
    stop=Event()
    def interrupted(signum,frame):stop.set()
    old={s:signal.signal(s,interrupted) for s in (signal.SIGINT,signal.SIGTERM)}
    try:print(json.dumps(run(C.load_plan(),ledger,transport,stop=stop)))
    finally:
        for s,handler in old.items():signal.signal(s,handler)

if __name__=='__main__':main()
