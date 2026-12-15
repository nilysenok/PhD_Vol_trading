"""Reproduce the exact initial stop inside branch(), audit against the repair."""
import io
import gzip
import subprocess
import pandas as pd
from .screen591 import ROOT,guard


def replay(check):
    guard(591,True,593)
    ref = 'a277389f3:models_v2/gl3v/gibrid/screen593.py'
    module = dict(__name__=__name__+'.original',__package__=__package__)
    exec(compile(subprocess.check_output(['git','show',ref]),ref,'exec'),module)
    out = {k:[] for k in ('ledger','support','effect','paths','groups','params')}
    b = io.BytesIO()
    try:
        module['branch']('full',2016,b,out)
    except AttributeError as ex:
        if str(ex)!="'bytes' object has no attribute 'items'":
            raise
        print('expected initial stop',repr(ex))
    else:
        raise AssertionError('stop not reproduced')
    ledger = pd.DataFrame(out['ledger'])
    assert len(ledger)==27 and set(ledger.block)=={'2015Q1'}
    folder = ROOT/'early_593_replay'
    if not check:
        folder.mkdir(exist_ok=False)
    for k in out:
        if k=='paths':
            continue
        payload = pd.DataFrame(out[k]).to_csv(index=False).encode()
        path = folder/f'{k}.csv'
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(k)
            if k=='ledger' and not (ROOT/'early_593/ledger.csv').read_bytes().startswith(payload):
                raise ValueError('ledger')
        else:
            with path.open('xb') as fp:
                fp.write(payload)
    if check:
        with gzip.open(ROOT/'early_593/predictions.gz','rb') as fp:
            assert fp.read(len(b.getvalue()))==b.getvalue()
        print('27 predictions and ledger rows bitwise identical')


if __name__=='__main__':
    import sys
    replay('--check' in sys.argv)
