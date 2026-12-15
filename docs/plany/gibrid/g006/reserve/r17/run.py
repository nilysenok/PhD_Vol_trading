"""R17 staged command; history requires a separate explicit owner signal."""
import argparse
from pathlib import Path
from reader import authorize

HERE=Path(__file__).resolve().parent


def main(token,stage):
    lock=authorize(token)
    from provider import Historical
    from engine import prepare,evaluate
    provider=Historical(lock);out=HERE/'out'
    if stage in ('prepare','all'):
        admitted=prepare(provider,out)
        if not admitted:
            print('UNAVAILABLE_PRELIMINARY_SUPPORT attempts=0',flush=True)
            return
    if stage in ('evaluate','all'):evaluate(provider,out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--history-authorized',required=True)
    p.add_argument('--stage',choices=('prepare','evaluate','all'),default='all')
    a=p.parse_args();main(a.history_authorized,a.stage)
