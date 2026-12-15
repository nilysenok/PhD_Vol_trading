"""Reproduce the initial stop using the archived code. K600A."""
import io
import gzip
import subprocess
import pandas as pd
from .screen591 import ROOT,guard


def replay(check):
    guard(597,True,597)
    ref = 'c0e9ed388:models_v2/gl3v/gibrid/screen597.py'
    module = dict(__name__=__name__+'.original',__package__=__package__)
    exec(compile(subprocess.check_output(['git','show',ref]),ref,'exec'),module)
    out = {k:[] for k in ('ledger','counts','gains','inputs','groups','params')}
    b = io.BytesIO()
    try:
        module['branch']('full',2016,b,out)
    except KeyError as ex:
        if ex.args!=('F',):
            raise
        tb = ex.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        assert tb.tb_frame.f_code.co_name=='evaluate'
        context = tb.tb_frame.f_locals
        print('expected initial stop',repr(ex))
    else:
        raise AssertionError('stop not reproduced')
    ledger = list(context['out']['ledger'])
    assert len(ledger)==8 and context['rule']=='V' and len(context['hashes'])==13
    ledger.append(dict(rule='V',**context['values'],days=len(context['axis']),sha256=context['hashes']['V']))
    data = pd.DataFrame(ledger)
    data.insert(0,'h',1)
    data.insert(0,'block','2015Q1')
    data.insert(0,'branch','full')
    folder = ROOT/'early_597_replay'
    if not check:
        folder.mkdir(exist_ok=False)
    for k,frame in [('ledger',data),('hashes',pd.DataFrame(context['hashes'].items(),columns=['rule','sha256']))]:
        payload = frame.to_csv(index=False).encode()
        path = folder/f'{k}.csv'
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(k)
            if k=='ledger' and not (ROOT/'early_597/ledger.csv').read_bytes().startswith(payload):
                raise ValueError('ledger')
        else:
            with path.open('xb') as fp:
                fp.write(payload)
    if check:
        with gzip.open(ROOT/'early_597/predictions.gz','rb') as fp:
            assert fp.read(len(b.getvalue()))==b.getvalue()
        print('13 predictions and 9 metrics bitwise identical')


if __name__=='__main__':
    import sys
    replay('--check' in sys.argv)
