"""Read only the 39 approved S6-06 public tables after a one-use receipt."""
import sys

from .authorized import Bindings
from .invariants import natural, require
from .review_input import run
from .sessions import supplemental

SOURCES=('sessions.py','test_sessions_peer_s606.py','runner.py','test_runner_peer_s606.py',
         'READ.md')


def main(args):
    require(len(args)==4 and args[0]=='01','trial revision summary_sha rows')
    return run(Bindings(args[1],args[2],natural(args[3])),supplemental,SOURCES)


if __name__=='__main__':
    print(main(sys.argv[1:]))
