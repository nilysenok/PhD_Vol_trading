"""Sealed artificial clock prefix; no real source reads or injected targets."""
from datetime import date,timedelta
import pandas as pd
from bootstrap import canonical,digest
from adapter import fixture_source,NAMES

def synthetic_source(mutate=False):
    rows=[];day=date(2014,1,1)
    while day<=date(2015,4,1):
        for i,name in enumerate(NAMES):
            value=2.**(i-15)
            if day>=date(2015,3,31):value*=1.001
            if mutate and day==date(2015,4,1):value*=1.125
            rows.append((name,pd.Timestamp(day),float(value)))
        day+=timedelta(days=1)
    frame=pd.DataFrame(rows,columns=['ticker','date','rv'])
    source=fixture_source(frame,'2016-12-31')
    signature=dict(identifier='SYNTHETIC_R22_NUM_DRIVER_CLOCK_V1',
                   evidence=source.evidence,first='2014-01-01',last='2015-04-01',
                   rows=len(frame),names=list(NAMES),future_mutated=mutate)
    return source,signature

def source_admission(source,expected):
    assert digest(source.evidence)==expected,'source input changed before replay'
