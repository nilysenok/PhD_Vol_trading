"""К615А. Reproduce the interrupted process via the exact prior module."""
import io
import subprocess
from hashlib import sha256
import pandas as pd
from .screen591 import ROOT,guard


def replay(check):
    guard(612,True,612)
    ref = 'e02b3ff65:models_v2/gl3v/gibrid/screen612.py'
    module = dict(__name__=__name__+'.original',__package__=__package__)
    exec(compile(subprocess.check_output(['git','show',ref]),ref,'exec'),module)
    data = {k:[] for k in ('ledger','counts','gains','groups','params','dates','features','budget')}
    data['support'] = module['support']()
    streams = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        module['branch'](tag,yr,streams[0],data,streams[1])
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    try:
        module['decision'](result)
    except AttributeError as ex:
        if str(ex)!="'DataFrame' object has no attribute 'CHANNELS'":
            raise
        initial = repr(ex)
    else:
        raise AssertionError('missing failure')
    assert len(result['ledger'])==1080
    values = {k+'.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    for stream,key,n in zip(streams,['ledger','features'],[1,13]):
        module['validate'](stream.getbuffer(),result[key],n)
    lines = [initial,ref]+[sha256(a).hexdigest()+' '+k for k,a in values.items()]
    for stream in streams:
        lines.append(sha256(stream.getbuffer()).hexdigest()+' '+str(stream.tell()))
    msg = ('\n'.join(lines)+'\n').encode()
    file = ROOT/'early_612_replay'/'reconstruction.txt'
    if check:
        assert file.read_bytes()==msg
        final = ROOT/'early_612'
        for k,b in values.items():
            assert (final/k).read_bytes()==b,k
        storage = (final/'storage.txt').read_text().splitlines()
        for row,stream in zip(storage[::-1],streams):
            assert row.split()[-2:]==[str(stream.tell()),sha256(stream.getbuffer()).hexdigest()]
        print('all reconstructed tables and two streams match')
    else:
        file.parent.mkdir(exist_ok=False)
        with file.open('xb') as f:
            f.write(msg)
    print(initial)


if __name__=='__main__':
    import sys
    replay('--check' in sys.argv)
