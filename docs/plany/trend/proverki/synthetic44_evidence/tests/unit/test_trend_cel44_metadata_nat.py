"""Accepted missing announcement metadata versus required pricing clocks."""
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from test_trend_cel44_manifest_collision import known_bundle
import cel_run44 as RUN


def accepted_event(announce):
    return pd.DataFrame({'ticker':['SBER'],'record':pd.to_datetime(['2014-12-18']),
        'cum':pd.to_datetime(['2014-12-17']),'dps':[1.],
        'announce':pd.to_datetime([announce]),'godna':[1],'godna_korr':[1]})


@pytest.mark.parametrize('where',['svod','events'])
def test_accepted_missing_announcement_is_hashable_and_distinct(tmp_path,where):
    missing=known_bundle();known=deepcopy(missing)
    if where=='svod':
        missing.svod=accepted_event(pd.NaT)
        known.svod=accepted_event('2014-12-01')
    else:
        missing.mk.ev={'SBER':accepted_event(pd.NaT)}
        known.mk.ev={'SBER':accepted_event('2014-12-01')}
    first=RUN.development_ledger44(missing,missing.mk.rate,tmp_path/'a'/'attempts.jsonl','missing')
    second=RUN.development_ledger44(known,known.mk.rate,tmp_path/'b'/'attempts.jsonl','known')
    assert first.inputSHA!=second.inputSHA
    repeated=RUN.development_ledger44(missing,missing.mk.rate,tmp_path/'c'/'attempts.jsonl','repeated')
    assert first.inputSHA==repeated.inputSHA
    first.assert_inputs(missing,missing.mk.rate)


@pytest.mark.parametrize('clock',['bar','rate','cal'])
@pytest.mark.parametrize('bad_date',['NaT','2022-01-03'])
def test_required_pricing_clock_NaT_or_future_remains_rejected(tmp_path,clock,bad_date):
    bundle=known_bundle();rate=bundle.mk.rate.copy()
    if clock=='bar':
        b=bundle.mk.bars['D']['SBER'];b.day=b.day.copy();b.day[-1]=np.datetime64(bad_date)
    elif clock=='rate':
        idx=rate.index.to_numpy(copy=True);idx[-1]=np.datetime64(bad_date)
        rate.index=pd.DatetimeIndex(idx)
    else:
        bundle.mk.cal['D']=bundle.mk.cal['D'].copy()
        bundle.mk.cal['D'][-1]=np.datetime64(bad_date)
    with pytest.raises(ValueError):
        RUN.development_ledger44(bundle,rate,tmp_path/'attempts.jsonl','badclock')
