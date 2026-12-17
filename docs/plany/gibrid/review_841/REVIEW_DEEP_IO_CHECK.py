"""Independent deep841 receipt/codec/closed-entry fixtures; no actual arrays."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from docs.plany.gibrid.deep_841 import io_guard as guard,output,runner


def rejected(fn):
    try:fn()
    except (ValueError,KeyError,FileNotFoundError):return
    raise AssertionError('EXPECTED_DEEP_IO_STOP')


def check():
    keys=[f'k{i:02}' for i in range(54)];permit={'same':'QUALITY'}
    rows=[dict(key=k,ledger_rows=24,counter_after=227246+24*(i+1)) for i,k in enumerate(keys)]
    receipt=dict(scope='OPTIONS841_DEV_QUALITY_ONLY',permit=permit,counter_before=227246,
        counter_after=228542,ledger_rows=1296,significance_computed=0,final_panels_read=0)
    guard.receipt_gate(receipt,permit,rows,keys)
    for key,value in (('scope','FINAL'),('permit',{}),('counter_before',227245),('counter_after',228541),
                      ('ledger_rows',1295),('significance_computed',1),('final_panels_read',1)):
        bad=dict(receipt,**{key:value});rejected(lambda:guard.receipt_gate(bad,permit,rows,keys))
    for bad in (rows[:-1],list(reversed(rows)),rows[:1]+rows[:-1]):
        rejected(lambda:guard.receipt_gate(receipt,permit,bad,keys))
    with patch.object(runner,'preflight',side_effect=ValueError('CLOSED')), \
         patch.object(np,'load',side_effect=AssertionError('FORBIDDEN_ARRAY_READ')):
        rejected(lambda:runner.run())
    value=dict(array=np.array([np.nan,1.]),date=np.array(['2016-01-01','NaT'],'datetime64[D]'),
        mask=np.array([True,False]),coefficient=np.array(['1.000000000000000000000000000001E-2']),moment=None)
    with TemporaryDirectory() as directory:
        path=Path(directory)/'fake.npz';output.store(path,value,False);raw=path.read_bytes()
        decoded=output.decode(path)
        for key in ('array','date','mask','coefficient'):np.testing.assert_array_equal(decoded[key],value[key])
        assert decoded['moment'] is None and output.encode(decoded)==raw
        output.store(path,value,True)
        try:output.store(path,value,False)
        except FileExistsError:pass
        else:raise AssertionError('REWRITE_ALLOWED')
    rejected(lambda:output.encode({'__array__':'reserved'}))
    rejected(lambda:output.encode(dict(object=np.array([object()],dtype=object))))
    print('PASS independent deepIO receipt mutations, closed-entry, NPZ/no-pickle/dates/NaNs/strings/None/exclusive; actual0')


if __name__=='__main__':check()
