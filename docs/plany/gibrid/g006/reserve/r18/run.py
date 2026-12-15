"""Staged R18 CLI; imports close IO, history requires owner signal and locks."""
from pathlib import Path
import sys,argparse
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[5]
# Direct execution and import from root must both resolve own helpers and loader.
for value in (str(REPO),str(HERE)):
    if value not in sys.path:sys.path.insert(0,value)


def main(token,stage,evaluation_permission=None):
    from reader import authorize
    from provider import Historical
    from engine import prepare,evaluate
    if stage=='evaluate' and not evaluation_permission:
        raise PermissionError('separate --evaluate-authorized signal required')
    if stage not in ('prepare','evaluate'):raise ValueError('no automatic prepare/evaluate chain')
    lock=authorize(token);provider=Historical(lock);out=HERE/'out'
    if stage=='prepare':
        if not prepare(provider,out):
            print('PREPARE_UNAVAILABLE loss_attempts=0 all_branches',flush=True)
            return
    if stage=='evaluate':evaluate(provider,out,evaluation_permission)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--history-authorized',required=True)
    parser.add_argument('--stage',choices=('prepare','evaluate'),default='prepare')
    parser.add_argument('--evaluate-authorized',default=None)
    args=parser.parse_args();main(args.history_authorized,args.stage,args.evaluate_authorized)
