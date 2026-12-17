"""Own raw-past/quality/location/clock construction; qualified reader is external."""
from dataclasses import dataclass
from datetime import date,timedelta
from hashlib import sha256
import json
import math
import numpy as np
import pandas as pd

NAMES=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
START=int(np.datetime64('2014-06-09','D').astype(int))
INVALID=(int(np.datetime64('2015-01-20','D').astype(int)),3)


def frozen(value):
    value=np.array(value);value.setflags(write=False);return value


@dataclass(frozen=True)
class Prefix:
    cut:int
    batches:tuple
    keys:tuple
    counts:np.ndarray
    location:np.ndarray
    pi:np.ndarray
    key_counts:np.ndarray
    denominator:np.ndarray
    active:np.ndarray
    status:str
    past_digest:str


def prepare(frame,cut):
    cut=int(np.datetime64(cut,'D').astype(int))
    if cut<=START:raise ValueError('independent source prefix coverage')
    lookup={};seen=set()
    for position,(stamp,name) in enumerate(frame[['date','ticker']].itertuples(index=False,name=None)):
        stamp=pd.Timestamp(stamp)
        if pd.isna(stamp) or stamp.tzinfo is not None or stamp!=stamp.normalize() or name not in NAMES:
            raise ValueError('independent source key schema')
        day=int(np.datetime64(stamp.date(),'D').astype(int));index=NAMES.index(name)
        if not START<=day<cut:continue
        if (day,index) in seen:raise ValueError('independent duplicate raw key')
        seen.add((day,index));value=float(frame['rv'].iloc[position])
        status=('DOMAIN_FAILURE' if not math.isfinite(value) or value<=0 else
                'KNOWN_IRAO_INVALID' if (day,index)==INVALID else 'POSITIVE')
        lookup[day,index]=(value,status)
    logs=[[] for _ in NAMES];key_counts=np.zeros((17,7),int);den=np.zeros(7,int)
    records=[];batches=[];bad=False
    for day in range(START,cut):
        weekday=(date(1970,1,1)+timedelta(days=day)).weekday();den[weekday]+=1
        indices=[];observations=[]
        for i in range(17):
            if (day,i) not in lookup:continue
            value,status=lookup[day,i];records.append((day,i,status,value.hex()));key_counts[i,weekday]+=1
            bad|=status=='DOMAIN_FAILURE'
            if status=='POSITIVE':
                value=math.log(value);logs[i].append(value);indices.append(i);observations.append(value)
        batches.append((day,frozen(np.asarray(indices,int)),frozen(np.asarray(observations,float))))
    counts=np.array(list(map(len,logs)))
    location=np.array([math.fsum(x)/len(x) if x else np.nan for x in logs])
    pi=np.divide(key_counts,den,out=np.full((17,7),np.nan),where=den>0)
    ready=(counts>=22).sum()>=9 and np.isfinite(location).all() and np.isfinite(pi).all()
    status='SOURCE_DOMAIN_FAILURE' if bad else 'READY' if ready else 'COLD_NO_FIT'
    digest=sha256(json.dumps(records,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return Prefix(cut,tuple(batches),tuple(records),frozen(counts),frozen(location),frozen(pi),
                  frozen(key_counts),frozen(den),frozen(counts>=22),status,digest)
