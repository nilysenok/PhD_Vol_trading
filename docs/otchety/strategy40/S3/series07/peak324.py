"""Identify the source of already recorded absolute peaks. Never read market outcomes."""
from datetime import datetime,timezone,date
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[3]/'data/run/strategy40/S3/324/02'
NAMES=('X','RAW','RES','Q','QRES','QRES-Q')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def locate(days,available,forecasts,calendar,feed,lag,peak):
    assert lag in (0,1) and len(days) and forecasts.shape==(len(days),5)
    assert np.isfinite(forecasts).all() and (calendar[1:]>calendar[:-1]).all()
    assert (days>='2015-01-05').all() and (days<='2021-12-30').all()
    idx=np.searchsorted(calendar,days)
    np.testing.assert_array_equal(calendar[idx],days)
    np.testing.assert_array_equal(feed[idx,0].astype(bool),available)
    for j,k in ((1,0),(2,0),(4,3)):
        np.testing.assert_array_equal(forecasts[~available,j],forecasts[~available,k])
    assert np.max(np.abs(forecasts))==peak
    full=np.column_stack([forecasts,forecasts[:,4]-forecasts[:,3]])
    result={}
    for col,name in enumerate(NAMES):
        r=int(np.argmax(np.abs(full[:,col])))
        j=idx[r]
        active=bool(available[r])
        row=dict(offset=r,day=str(days[r]),active=active,values=full[r].tolist())
        if active:
            p,e=map(lambda x:date.fromordinal(int(x)),feed[j,9:11])
            d=date.fromisoformat(str(days[r]))
            assert j>=lag
            asof=date.fromisoformat(str(calendar[j-lag]))
            assert p<asof<=d<e and p>=date(2015,1,1) and e<=date(2021,12,30)
            assert tuple(feed[j,4:6])==((d-p).days,(e-d).days)
            row.update(announcement=str(p),effective=str(e),asof=str(asof),z=feed[j,1:3].tolist())
        result[name]=row
    return result


def run():
    assert __debug__
    files=['peak324.py','test_s3_peak324.py','PEAK_METHOD324.md','log324.jsonl','out324.json',
           'REPORT324.md','VERIFY324.md','SCREEN324.md','SCREEN321V2.md']
    subprocess.run(['git','ls-files','--error-unmatch','--',*files],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(['git','diff','--exit-code','HEAD','--',*files],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    pins={k:sha(HERE/k) for k in files}
    records=list(map(json.loads,(HERE/'log324.jsonl').read_text().splitlines()))
    assert records[0]['attempt']=='02' and records[0]['event']=='START' and records[-1]['event']=='COMPLETE'
    assert records[-1]['result']==pins['out324.json']
    ev=json.loads((HERE/'out324.json').read_text())['evidence']
    inputs={k+'.npz':v['sha'] for k,v in ev['screens'].items()}
    assert set(inputs)=={'normal.npz','late.npz'}
    inputs['index.npz']=ev['calendar']
    inputs['journal.jsonl']=pins['log324.jsonl']
    with (HERE/'logPEAK324.jsonl').open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),
                                  **values),allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',check='324/02 saved forecasts only',files=pins,inputs=inputs)
        try:
            assert all(sha(BASE/k)==v for k,v in inputs.items())
            with np.load(BASE/'index.npz',allow_pickle=False) as index:
                for lag,label in enumerate(('normal','late')):
                    peak=max(v['peak'] for v in ev['screens'][label]['training'])
                    with np.load(BASE/(label+'.npz'),allow_pickle=False) as z:
                        rows=locate(z['days'],z['available'],z['forecast'],index['days'],index[label],lag,peak)
                    emit('PEAK',kind=label,columns=NAMES,rows=rows)
            assert all(sha(HERE/k)==v for k,v in pins.items())
            emit('COMPLETE',trials=0)
        except BaseException as e:
            emit('STOP',kind=type(e).__name__)
            raise


if __name__=='__main__':
    run()
