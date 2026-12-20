"""Extend the pinned runner with one bounded metals protocol, preserving USD replays."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import json
import os
import subprocess
import sys
import flow7
from flow7 import HERE,admit7 as a,flow3,s,digest
import driver7
import review7
import metals7
import screen7

OBSERVED = a.SOURCE/'observed.py'
PIN = '6016743ca7bfbe21991d4160e1b95f526a8a4ca2210abe4ed341bf82d87faf14'
base_family,base_method,base_freeze = a.family,a.method,flow7.freeze


def family(n):
    return 'metals' if 314<=n<=317 else base_family(n)


def method(n,attempt):
    reg=base_method(n,attempt)
    if n>=314:
        assert digest(OBSERVED)==PIN and metals7.path()==OBSERVED
        reg['observed']=PIN
        if n==314:
            reg['previews'].extend(base_method(310,attempt)['previews'][27:])
        assert len(set(reg['previews']))==(49 if n==314 else 27)
    return reg


def freeze(n):
    assert 314<=n<=317
    pins=base_freeze(n)
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,str(OBSERVED)],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    assert digest(OBSERVED)==PIN
    pins[os.path.relpath(OBSERVED,HERE)]=PIN
    return pins


@contextmanager
def context():
    with ExitStack() as stack:
        for obj,key,operation in ((a,'family',family),(a,'method',method),
                      (flow3,'previous',flow7.previous),(flow3,'describe',flow7.describe),
                      (flow3,'freeze',freeze),(flow3,'limits',flow7.limits),
                      (screen7,'before',metals7.before),(review7,'verify',metals7.verify)):
            stack.enter_context(patch.object(obj,key,operation))
        yield


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and 314<=n<=317 and len(attempt)==2 and attempt.isdigit()
    with context():
        if job=='admit':
            with a.record(n,attempt).open('x') as out:
                print(json.dumps(method(n,attempt),indent=2),file=out)
        elif job=='freeze':
            print(len(freeze(n)))
        elif job=='flow':
            s.main(n,attempt,driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage7.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
