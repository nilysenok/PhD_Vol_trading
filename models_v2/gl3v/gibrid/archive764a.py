"""Reconstruct only the lost prefix of K767-A under the K767-B amendment."""
import traceback
import sys
import subprocess
from hashlib import sha256
import pandas as pd
from . import screen764 as a,screen764b as fixed
from .screen591 import ROOT

FILE=ROOT/'deep_764/ARCHIVE_A.csv'


def reconstruct():
    a.guard(762,False,764)
    fixed.signed()
    path='models_v2/gl3v/gibrid/screen764.py'
    assert subprocess.check_output(['git','show','640e4ebd7:'+path])==(ROOT.parents[2]/path).read_bytes()
    assert not FILE.exists()
    rows=[]
    def limited(yr):
        assert yr==2016
        return blocks(yr)[:2]
    def capture(*args):
        local=sys._getframe(1).f_locals
        key=local['key']
        assert key['branch']=='full' and key['block'] in ('2015Q1','2015Q2')
        evaluate(*args)
        ledger=args[-1]['ledger']
        assert len(ledger)==25 and len(set(r['rule'] for r in ledger))==25
        rows.extend(dict(**key,**r) for r in ledger)
    evaluate,blocks=a.evaluate,a.blocks
    a.evaluate,a.blocks=capture,limited
    try:
        # Never continue past the original failure, even if it is absent.
        with a.io.BytesIO() as data:
            a.getcontext().prec=72
            a.prepare('full',2016,{k:[] for k in ('support','params','effects','ledger','groups')},True,data)
    except AssertionError as err:
        end=traceback.extract_tb(err.__traceback__)[-1]
        assert end.filename.endswith('/screen764.py') and end.lineno==105
        last=rows[-1]
        print('Reconstruction only',end.lineno,last['block'],last['h'],len(rows))
        payload=pd.DataFrame(rows).to_csv(index=False).encode()
        with FILE.open('xb') as f:
            f.write(payload)
        print(sha256(payload).hexdigest())
    else:
        raise RuntimeError('No matching failure')
    finally:
        a.evaluate,a.blocks=evaluate,blocks


def check():
    a.guard(762,True,764)
    fixed.signed()
    old=pd.read_csv(FILE,float_precision='round_trip')
    b=pd.read_csv(fixed.DIR/'ledger.csv',float_precision='round_trip')
    b=b[b.rule!='XP'].copy()
    b.rule=b.rule.str.replace('_','',regex=False)
    keys=['branch','block','h','rule']
    result=b.set_index(keys).loc[old.set_index(keys).index]
    pd.testing.assert_frame_equal(old.set_index(keys),result,check_exact=True)
    print('Exact matches',len(result))


if __name__=='__main__':
    check() if '--check' in sys.argv else reconstruct()
