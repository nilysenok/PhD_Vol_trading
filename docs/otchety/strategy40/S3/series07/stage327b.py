"""Re-admission only. Preserve the metadata and the incomplete reserve of 327/01."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import os
import subprocess
import sys
import scipy
import stage327 as old
from stage327 import a,digest,HERE,balances7,screen7,flow3,federal7
import reliable_observed as solver

CODE = '6af96f453e6429c1036709cfe13a7d691dbea6ee5f0b7789855caefe623939e0'
PROTOCOL = '860ac0821956d0f6731539fc74d0a771127a43dc3597072bfb50cd4b82b8371b'
FILES = {a.SOURCE/'reliable_observed.py':CODE,a.SOURCE/'SOLVER.md':PROTOCOL}


def method(n,attempt):
    reg=old.method(n,attempt)
    if n>=328 or (n,attempt)==(327,'02'):
        assert Path(solver.__file__).resolve()==a.SOURCE/'reliable_observed.py'
        assert scipy.__version__=='1.13.1' and solver.TOL==2.**-26
        assert solver.standard is federal7.stable_observed.standard and solver.c is a.cond
        assert all(digest(path)==value for path,value in FILES.items())
        reg.update(gelss=CODE,solver=PROTOCOL,scipy='1.13.1')
    return reg


def freeze(n):
    import retry327
    pins=old.freeze(n)
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,FILES)],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    for path,value in FILES.items():
        assert digest(path)==value
        pins[os.path.relpath(path,HERE)]=value
    return retry327.pin(n,pins)


def measure(n,folder,d,base,dates,feeds):
    from bank_forecast7 import measure as execute
    from retry327 import MASK
    if n==327:
        assert digest(folder/'balance_masks.npz')==MASK
    return execute(n,folder,d,base,dates,feeds)


@contextmanager
def context():
    with old.context(), ExitStack() as stack:
        for obj,key,operation in ((a,'method',method),(flow3,'freeze',freeze),
             (federal7.stable_observed,'predict',solver.predict),(balances7,'measure',measure)):
            stack.enter_context(patch.object(obj,key,operation))
        yield


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and (n,attempt) in ((327,'02'),(328,'01'),(329,'01'))
    with context():
        if job=='admit':
            with a.record(n,attempt).open('x') as out:
                print(old.json.dumps(method(n,attempt),indent=2),file=out)
        elif job=='freeze':
            print(len(freeze(n)))
        elif job=='flow':
            old.s.main(n,attempt,old.driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage327b.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
