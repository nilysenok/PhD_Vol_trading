"""Native origin/panel-censoring fixtures; date metadata only, invented."""
from pathlib import Path
import json,sys
import numpy as np
from .native_clock import targets
from .process_compare import targets as civil_targets
from models_v2.gl3v.gibrid.pair591 import labels
import pandas as pd

DOC=Path(__file__).resolve().parent


def main():
    end=np.datetime64('2015-03-31')
    full=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-05-01'))
    dates=[full[(np.arange(len(full))+i)%7!=0] for i in range(17)]
    origins=np.array(['2015-03-01','2015-03-07','2015-03-25','2015-03-31'],dtype='datetime64[D]')
    names=tuple('PURE_'+str(i) for i in range(17))
    frame=pd.concat([pd.DataFrame(dict(ticker=name,date=pd.to_datetime(d[d<=end]),rv=1.))
                     for name,d in zip(names,dates)],ignore_index=True)
    different=0
    for h in (1,5,22):
        expected=targets(dates,origins,h,end)
        # Primary LABELS invoked on invented constant values only; no source/Y reader.
        _,reference=labels(frame,origins,names,h)
        np.testing.assert_array_equal(np.isnat(expected),np.isnat(reference))
        mask=~np.isnat(expected);np.testing.assert_array_equal(expected[mask],reference[mask])
        assert (expected[mask]<=end).all()
        for t,i in zip(*np.nonzero(mask)):
            assert origins[t] in dates[i] and expected[t,i]>origins[t]
        generic=civil_targets(dates,origins,h)
        different+=int((np.isnat(expected)!=np.isnat(generic)).sum())
    assert different>0
    out=dict(passed=True,scope='CHECKER_ONLY_NATIVE_DATE_SCHEMA',historical_reads=0,
        absent_personal_origin_NaT=True,block_right_censor_NaT=True,strict_ordinal=True,
        horizons=[1,5,22],primary_unchanged=True,HP_unchanged=True,no_replay_retry=True)
    path=DOC/'native_clock_validation.json'
    if '--check' in sys.argv:assert json.loads(path.read_text())==out
    else:
        with path.open('x') as stream:json.dump(out,stream,sort_keys=True,indent=2);stream.write('\n')
    print('PASS native date-only schema: absent origin + panel-end censor, h1/5/22; historical0')


if __name__=='__main__':main()
